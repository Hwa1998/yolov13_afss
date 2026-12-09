# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
AFSS: Anti-Forgetting Sampling Strategy for Efficient YOLO Training (CVPR 2026)

Reference:
    "Does YOLO Really Need to See Every Training Image in Every Epoch?"

Core idea:
    - Compute per-image learning sufficiency: S_i = min(Precision_i, Recall_i)
    - Classify images as Easy / Moderate / Hard based on sufficiency
    - Sample each difficulty level at different rates:
        * Hard: 100% every epoch
        * Moderate: ~40% (forced coverage + random)
        * Easy: ~2% (forced review + random diversity)
    - Update states every N epochs to avoid overhead

Optimizations (P0-P2):
    P0-1: Progressive easy/moderate ratio — increase ratios in late training for deep feature refinement
    P0-2: Dynamic thresholds — raise easy_thresh/hard_thresh over time to keep more images in Moderate
    P1-3: Object-level sufficiency — downgrade Easy to Moderate if small/rare objects are still missed
    P1-4: Class-aware sampling — force-include images containing weak classes
    P1-5: Multi-round adapt_ratios — re-adapt periodically instead of only once

Usage:
    from ultralytics.utils.afss import AFSSManager, AFSSBatchSampler

    manager = AFSSManager(num_images=10000)
    sampler = AFSSBatchSampler(manager, batch_size=16)
    # In training loop, call manager.update_metrics() and manager.should_update()
"""

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from torch.utils.data import BatchSampler

from ultralytics.utils import LOGGER


class AFSSManager:
    """
    Manages the Anti-Forgetting Sampling Strategy for YOLO training.

    Tracks per-image learning sufficiency and determines which images
    should participate in each training epoch based on difficulty level.
    """

    def __init__(
        self,
        num_images: int,
        easy_thresh: float = 0.85,
        hard_thresh: float = 0.55,
        easy_ratio: float = 0.02,
        moderate_ratio: float = 0.4,
        update_interval: int = 5,
        easy_review_interval: int = 10,
        moderate_review_interval: int = 3,
        warmup_epochs: int = 10,
        # P0-P2 optimization params
        total_epochs: int = 300,
        progressive_ratio: bool = True,
        dynamic_thresh: bool = True,
        object_level: bool = True,
        class_aware: bool = True,
        multi_adapt: bool = True,
        progressive_easy_max: float = 0.15,
        progressive_mod_max: float = 0.70,
        dynamic_thresh_max_easy: float = 0.92,
        dynamic_thresh_max_hard: float = 0.65,
        small_area_ratio: float = 0.02,
        weak_class_thresh: float = 0.7,
        num_classes: int = 80,
    ):
        """
        Initialize AFSS manager.

        Args:
            num_images: Total number of training images.
            easy_thresh: Sufficiency threshold above which an image is Easy.
            hard_thresh: Sufficiency threshold below which an image is Hard.
            easy_ratio: Target fraction of Easy images sampled per epoch (~2%).
            moderate_ratio: Target fraction of Moderate images sampled per epoch (~40%).
            update_interval: Number of epochs between state updates.
            easy_review_interval: Max epochs an Easy image can go without being reviewed.
            moderate_review_interval: Max epochs a Moderate image can go without being reviewed.
            warmup_epochs: Number of initial epochs where all images participate (no AFSS).
            total_epochs: Total training epochs (for progressive ratio / dynamic threshold).
            progressive_ratio: P0-1 — progressively increase ratios in late training.
            dynamic_thresh: P0-2 — dynamically raise thresholds over time.
            object_level: P1-3 — object-level sufficiency (downgrade Easy if small/rare objects missed).
            class_aware: P1-4 — class-aware sampling (force-include images with weak classes).
            multi_adapt: P1-5 — re-run adapt_ratios periodically instead of only once.
            progressive_easy_max: Max easy_ratio when progressive ratio is enabled.
            progressive_mod_max: Max moderate_ratio when progressive ratio is enabled.
            dynamic_thresh_max_easy: Max easy_thresh when dynamic threshold is enabled.
            dynamic_thresh_max_hard: Max hard_thresh when dynamic threshold is enabled.
            small_area_ratio: Objects smaller than this fraction of image area are "small".
            weak_class_thresh: Classes with mean sufficiency below this are "weak".
            num_classes: Number of detection classes (for class-aware sampling).
        """
        self.num_images = num_images
        self.easy_thresh = easy_thresh
        self.hard_thresh = hard_thresh
        self.easy_ratio = easy_ratio
        self.moderate_ratio = moderate_ratio
        self.update_interval = update_interval
        self.easy_review_interval = easy_review_interval
        self.moderate_review_interval = moderate_review_interval
        self.warmup_epochs = warmup_epochs

        # P0-P2 optimization config
        self.total_epochs = total_epochs
        self.progressive_ratio = progressive_ratio
        self.dynamic_thresh = dynamic_thresh
        self.object_level = object_level
        self.class_aware = class_aware
        self.multi_adapt = multi_adapt
        self.progressive_easy_max = progressive_easy_max
        self.progressive_mod_max = progressive_mod_max
        self.dynamic_thresh_max_easy = dynamic_thresh_max_easy
        self.dynamic_thresh_max_hard = dynamic_thresh_max_hard
        self.small_area_ratio = small_area_ratio
        self.weak_class_thresh = weak_class_thresh
        self.num_classes = num_classes

        # Store base ratios for progressive scaling
        self._base_easy_ratio = easy_ratio
        self._base_moderate_ratio = moderate_ratio
        self._base_easy_thresh = easy_thresh
        self._base_hard_thresh = hard_thresh

        # Per-image state arrays (numpy for efficiency)
        # Initialize all as Hard (sufficiency=0) so all images participate initially
        self.precision = np.zeros(num_images, dtype=np.float32)
        self.recall = np.zeros(num_images, dtype=np.float32)
        self.sufficiency = np.zeros(num_images, dtype=np.float32)  # min(P, R)
        self.last_used_epoch = np.full(num_images, -1, dtype=np.int32)  # -1 means never used

        # P1-3: Object-level info — per-image flags for missed small/rare objects
        self.has_missed_small = np.zeros(num_images, dtype=bool)
        self.has_missed_rare = np.zeros(num_images, dtype=bool)

        # P1-4: Class-aware — which classes each image contains
        self.image_classes: List[List[int]] = [[] for _ in range(num_images)]
        self._weak_classes: set = set()

        # Current epoch tracker (set externally by trainer)
        self.current_epoch: int = 0

        # Cache for difficulty classification
        self._easy_indices: List[int] = []
        self._moderate_indices: List[int] = []
        self._hard_indices: List[int] = []
        self._classify_dirty = True  # needs reclassification after update

        # Adaptive tuning: adjust ratios after real distribution is known
        self._adapted = False
        self._adapt_count = 0  # P1-5: track number of adapt calls

    def _compute_progress(self) -> float:
        """Compute training progress in [0, 1] for progressive/dynamic features."""
        if self.total_epochs <= self.warmup_epochs:
            return 1.0
        progress = (self.current_epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
        return min(1.0, max(0.0, progress))

    def _get_dynamic_easy_thresh(self) -> float:
        """P0-2: Get current easy_thresh, dynamically raised with training progress."""
        if not self.dynamic_thresh:
            return self.easy_thresh
        progress = self._compute_progress()
        return self._base_easy_thresh + (self.dynamic_thresh_max_easy - self._base_easy_thresh) * progress

    def _get_dynamic_hard_thresh(self) -> float:
        """P0-2: Get current hard_thresh, dynamically raised with training progress."""
        if not self.dynamic_thresh:
            return self.hard_thresh
        progress = self._compute_progress()
        return self._base_hard_thresh + (self.dynamic_thresh_max_hard - self._base_hard_thresh) * progress

    def _get_dynamic_easy_ratio(self) -> float:
        """P0-1: Increase Easy sampling without decreasing an auto-tuned base ratio."""
        if not self.progressive_ratio:
            return self.easy_ratio
        progress = self._compute_progress()
        target = max(self.easy_ratio, self.progressive_easy_max)
        return self.easy_ratio + (target - self.easy_ratio) * progress

    def _get_dynamic_moderate_ratio(self) -> float:
        """P0-1: Increase Moderate sampling without decreasing an auto-tuned base ratio."""
        if not self.progressive_ratio:
            return self.moderate_ratio
        progress = self._compute_progress()
        target = max(self.moderate_ratio, self.progressive_mod_max)
        return self.moderate_ratio + (target - self.moderate_ratio) * progress

    def update_metrics(
        self,
        image_indices: np.ndarray,
        precisions: np.ndarray,
        recalls: np.ndarray,
        current_epoch: int,
        # P1-3: Object-level info (optional)
        missed_small_flags: Optional[np.ndarray] = None,
        missed_rare_flags: Optional[np.ndarray] = None,
        # P1-4: Class info (optional)
        image_classes_list: Optional[List[List[int]]] = None,
    ) -> None:
        """
        Update precision/recall for specified images and recompute sufficiency.

        Args:
            image_indices: Array of dataset indices that were evaluated.
            precisions: Per-image precision values (same length as image_indices).
            recalls: Per-image recall values (same length as image_indices).
            current_epoch: The epoch at which this evaluation was performed.
            missed_small_flags: P1-3 — bool array, True if image has missed small objects.
            missed_rare_flags: P1-3 — bool array, True if image has missed rare-class objects.
            image_classes_list: P1-4 — list of class lists for each evaluated image.
        """
        image_indices = np.asarray(image_indices, dtype=np.int64)
        precisions = np.asarray(precisions, dtype=np.float32)
        recalls = np.asarray(recalls, dtype=np.float32)

        self.precision[image_indices] = precisions
        self.recall[image_indices] = recalls
        self.sufficiency[image_indices] = np.minimum(precisions, recalls)

        # P1-3: Update object-level flags
        if self.object_level and missed_small_flags is not None:
            self.has_missed_small[image_indices] = missed_small_flags
        if self.object_level and missed_rare_flags is not None:
            self.has_missed_rare[image_indices] = missed_rare_flags

        # P1-4: Update image class info
        if self.class_aware and image_classes_list is not None:
            for i, idx in enumerate(image_indices):
                if i < len(image_classes_list):
                    self.image_classes[idx] = list(image_classes_list[i])

            # Recompute weak classes
            self._compute_weak_classes()

        self._classify_dirty = True

    def _compute_weak_classes(self) -> None:
        """P1-4: Identify classes with low mean sufficiency across their images."""
        class_sufficiencies: Dict[int, List[float]] = {}
        for idx in range(self.num_images):
            s = self.sufficiency[idx]
            for cls in self.image_classes[idx]:
                if cls not in class_sufficiencies:
                    class_sufficiencies[cls] = []
                class_sufficiencies[cls].append(s)

        self._weak_classes = set()
        for cls, suffs in class_sufficiencies.items():
            mean_s = sum(suffs) / len(suffs) if suffs else 0.0
            if mean_s < self.weak_class_thresh:
                self._weak_classes.add(cls)

    def classify_images(self) -> Tuple[List[int], List[int], List[int]]:
        """
        Classify all images into Easy / Moderate / Hard based on sufficiency.

        P0-2: Uses dynamic thresholds that increase with training progress.
        P1-3: Downgrades Easy to Moderate if small/rare objects are still missed.

        Returns:
            Tuple of (easy_indices, moderate_indices, hard_indices).
        """
        if not self._classify_dirty:
            return self._easy_indices, self._moderate_indices, self._hard_indices

        # P0-2: Dynamic thresholds
        cur_easy_thresh = self._get_dynamic_easy_thresh()
        cur_hard_thresh = self._get_dynamic_hard_thresh()

        easy, moderate, hard = [], [], []
        for i in range(self.num_images):
            s = self.sufficiency[i]

            # P1-3: Object-level downgrade — if still missing small/rare objects, not truly Easy
            has_critical_miss = (
                self.object_level and
                (self.has_missed_small[i] or self.has_missed_rare[i])
            )

            if s >= cur_easy_thresh and not has_critical_miss:
                easy.append(i)
            elif s < cur_hard_thresh:
                hard.append(i)
            else:
                moderate.append(i)

        self._easy_indices = easy
        self._moderate_indices = moderate
        self._hard_indices = hard
        self._classify_dirty = False

        return easy, moderate, hard

    def sample_indices(self, current_epoch: int) -> List[int]:
        """
        Determine which image indices should participate in this epoch's training.

        During warmup (epoch < warmup_epochs), all images participate.
        Otherwise, applies three-tiered sampling:
            - Hard: 100% full coverage
            - Moderate: dynamic ratio (forced coverage + random fill)
            - Easy: dynamic ratio (forced review + random diversity)

        P0-1: Ratios progressively increase with training progress.
        P1-4: Images containing weak classes are force-included.

        Args:
            current_epoch: The current training epoch number (0-based).

        Returns:
            List of image indices to use for training this epoch.
        """
        self.current_epoch = current_epoch

        # During warmup: all images participate, mark as used
        if current_epoch < self.warmup_epochs:
            all_indices = list(range(self.num_images))
            self.last_used_epoch[:] = current_epoch
            return all_indices

        # Thresholds depend on epoch, so cached classes must be refreshed every epoch.
        if self.dynamic_thresh:
            self._classify_dirty = True
        easy, moderate, hard = self.classify_images()
        selected = []

        # P0-1: Get dynamic ratios
        cur_easy_ratio = self._get_dynamic_easy_ratio()
        cur_moderate_ratio = self._get_dynamic_moderate_ratio()

        # P1-4: Class-aware — force-include images with weak classes
        weak_image_set = set()
        if self.class_aware and self._weak_classes:
            for idx in easy + moderate:
                if any(c in self._weak_classes for c in self.image_classes[idx]):
                    weak_image_set.add(idx)

        # --- Hard images: 100% full coverage ---
        selected.extend(hard)
        for idx in hard:
            self.last_used_epoch[idx] = current_epoch

        # --- P1-4: Force-include weak-class images (from Easy + Moderate) ---
        if weak_image_set:
            for idx in weak_image_set:
                if idx not in set(selected):
                    selected.append(idx)
                    self.last_used_epoch[idx] = current_epoch
            LOGGER.debug(
                f"AFSS: Force-included {len(weak_image_set)} images with weak classes "
                f"(weak classes: {sorted(self._weak_classes)})"
            )

        # --- Moderate images: dynamic ratio (forced coverage + random fill) ---
        if moderate:
            # Exclude already-selected weak-class images from moderate pool
            mod_pool = [idx for idx in moderate if idx not in weak_image_set]
            n_moderate_target = max(1, int(len(moderate) * cur_moderate_ratio))

            # Forced coverage: images not used in last `moderate_review_interval` epochs
            forced = [
                idx for idx in mod_pool
                if (current_epoch - self.last_used_epoch[idx]) >= self.moderate_review_interval
            ]
            # Cap forced to target
            if len(forced) > n_moderate_target:
                forced = random.sample(forced, n_moderate_target)

            selected.extend(forced)
            for idx in forced:
                self.last_used_epoch[idx] = current_epoch

            # Random fill from remaining moderate
            forced_set = set(forced)
            remaining = [idx for idx in mod_pool if idx not in forced_set]
            n_random = max(0, n_moderate_target - len(forced))
            if remaining and n_random > 0:
                n_random = min(n_random, len(remaining))
                random_fill = random.sample(remaining, n_random)
                selected.extend(random_fill)
                for idx in random_fill:
                    self.last_used_epoch[idx] = current_epoch

        # --- Easy images: dynamic ratio (forced review + random diversity) ---
        if easy:
            # Exclude already-selected weak-class images from easy pool
            easy_pool = [idx for idx in easy if idx not in weak_image_set]
            n_easy_target = max(1, int(len(easy) * cur_easy_ratio))
            # Split target: half forced review, half random diversity (forced never exceeds half)
            n_forced = n_easy_target // 2

            # Forced review: images not used in last `easy_review_interval` epochs
            forced = [
                idx for idx in easy_pool
                if (current_epoch - self.last_used_epoch[idx]) >= self.easy_review_interval
            ]
            if len(forced) > n_forced:
                forced = random.sample(forced, n_forced)

            selected.extend(forced)
            for idx in forced:
                self.last_used_epoch[idx] = current_epoch

            # Random diversity from remaining easy
            forced_set = set(forced)
            remaining = [idx for idx in easy_pool if idx not in forced_set]
            # Keep the Easy quota strictly conserved: fill whatever forced review did not cover
            n_random = n_easy_target - len(forced)
            if remaining and n_random > 0:
                n_random = min(n_random, len(remaining))
                random_fill = random.sample(remaining, n_random)
                selected.extend(random_fill)
                for idx in random_fill:
                    self.last_used_epoch[idx] = current_epoch

        return selected

    def should_update(self, current_epoch: int) -> bool:
        """
        Check if AFSS states should be updated at this epoch.

        Update happens every `update_interval` epochs, but only after warmup.

        Args:
            current_epoch: The current epoch number (0-based).

        Returns:
            True if metrics should be recomputed this epoch.
        """
        if current_epoch < self.warmup_epochs:
            return False
        # Update at warmup_epochs, warmup_epochs+interval, warmup_epochs+2*interval, ...
        return (current_epoch - self.warmup_epochs) % self.update_interval == 0

    def mark_used(self, indices: np.ndarray, epoch: int) -> None:
        """
        Mark given image indices as used at the specified epoch.
        Called after each batch to track actual usage.

        Args:
            indices: Array of image indices that participated in training.
            epoch: The epoch in which they were used.
        """
        indices = np.asarray(indices, dtype=np.int64)
        self.last_used_epoch[indices] = epoch

    def get_stats(self) -> dict:
        """
        Get current distribution statistics of Easy/Moderate/Hard images.

        Returns:
            Dict with counts and percentages for each difficulty level.
        """
        easy, moderate, hard = self.classify_images()
        total = self.num_images
        return {
            "easy": len(easy),
            "moderate": len(moderate),
            "hard": len(hard),
            "easy_pct": 100.0 * len(easy) / total if total > 0 else 0,
            "moderate_pct": 100.0 * len(moderate) / total if total > 0 else 0,
            "hard_pct": 100.0 * len(hard) / total if total > 0 else 0,
            "mean_sufficiency": float(self.sufficiency.mean()),
            "cur_easy_thresh": self._get_dynamic_easy_thresh(),
            "cur_hard_thresh": self._get_dynamic_hard_thresh(),
            "cur_easy_ratio": self._get_dynamic_easy_ratio(),
            "cur_moderate_ratio": self._get_dynamic_moderate_ratio(),
            "weak_classes": len(self._weak_classes),
        }

    def adapt_ratios(self, batch_size: int = 16) -> Optional[Dict]:
        """
        Adjust easy_ratio / moderate_ratio based on actual difficulty distribution.

        P1-5: With multi_adapt=True, re-runs every 3 evaluation cycles instead of only once.

        Should be called after each AFSS update (when real P/R values are available
        from compute_per_image_metrics). Uses the actual Easy/Moderate/Hard counts
        to ensure the active set is large enough.

        Args:
            batch_size: Training batch size, used for minimum-batches constraint.

        Returns:
            Dict describing the adaptation if ratios were changed, else None.
        """
        # P1-5: Multi-round adapt logic
        if self._adapted and not self.multi_adapt:
            return None  # original behavior: only once

        if self._adapted and self.multi_adapt:
            # Re-adapt every 3 evaluation cycles
            if self._adapt_count % 3 != 0:
                self._adapt_count += 1
                return None

        easy, moderate, hard = self.classify_images()
        n_easy = len(easy)
        n_mod = len(moderate)
        n_hard = len(hard)
        n_total = n_easy + n_mod + n_hard
        if n_total == 0:
            return None

        old_er = self._base_easy_ratio
        old_mr = self._base_moderate_ratio

        # Current active set with real distribution (using base ratios)
        active = n_hard + int(n_mod * self._base_moderate_ratio) + int(n_easy * self._base_easy_ratio)
        active_ratio = active / n_total

        # Minimum constraints
        min_active_ratio = 0.25
        min_active_count = max(batch_size * 16, batch_size * 5)

        # Iteratively bump base ratios until constraints are met
        max_iter = 50
        for _ in range(max_iter):
            if active_ratio >= min_active_ratio and active >= min_active_count:
                break
            bumped = False
            if self._base_easy_ratio < 0.80:
                self._base_easy_ratio = min(0.80, self._base_easy_ratio * 1.15)
                bumped = True
            if self._base_moderate_ratio < 0.95:
                self._base_moderate_ratio = min(0.95, self._base_moderate_ratio * 1.10)
                bumped = True
            # Recalculate
            active = n_hard + int(n_mod * self._base_moderate_ratio) + int(n_easy * self._base_easy_ratio)
            active_ratio = active / n_total
            if not bumped:
                break

        # Sync current ratios with adapted base ratios
        self.easy_ratio = self._base_easy_ratio
        self.moderate_ratio = self._base_moderate_ratio

        self._adapted = True
        self._adapt_count += 1
        self._classify_dirty = True  # force reclassification on next sample

        # Only return info if ratios actually changed
        changed = (abs(self._base_easy_ratio - old_er) > 0.001 or
                   abs(self._base_moderate_ratio - old_mr) > 0.001)
        if not changed:
            return None

        return {
            "old_easy_ratio": old_er,
            "old_moderate_ratio": old_mr,
            "new_easy_ratio": self._base_easy_ratio,
            "new_moderate_ratio": self._base_moderate_ratio,
            "n_easy": n_easy,
            "n_moderate": n_mod,
            "n_hard": n_hard,
            "active": active,
            "active_ratio": active_ratio,
            "adapt_count": self._adapt_count,
        }


class AFSSBatchSampler:
    """
    Batch sampler that uses AFSS to determine which images to include per epoch.

    Replaces the standard shuffle-based batch sampler during training when AFSS is enabled.
    Designed to work with Ultralytics' InfiniteDataLoader / _RepeatSampler, which calls
    iter() only once and then yields from that generator forever.  We therefore run an
    infinite loop inside __iter__ and re-compute the active set whenever the epoch changes.
    """

    def __init__(self, afss_manager: AFSSManager, batch_size: int, drop_last: bool = False):
        """
        Args:
            afss_manager: The AFSSManager instance controlling sampling strategy.
            batch_size: Number of images per batch.
            drop_last: Whether to drop the last incomplete batch.
        """
        self.afss = afss_manager
        self.batch_size = batch_size
        self.drop_last = drop_last
        # Cache so __len__ does not call sample_indices (which has side-effects)
        self._last_epoch: int = -1
        self._last_active_indices: List[int] = []

    def _compute_active(self) -> List[int]:
        """Recompute active indices if the epoch has changed since last call."""
        epoch = self.afss.current_epoch
        if epoch != self._last_epoch:
            self._last_epoch = epoch
            self._last_active_indices = self.afss.sample_indices(epoch)
        return self._last_active_indices

    def __iter__(self):
        """
        Infinite generator compatible with _RepeatSampler.

        _RepeatSampler calls iter() once and then ``yield from`` forever.
        We therefore loop indefinitely, recomputing the active set each time
        the manager's current_epoch changes.
        """
        while True:
            active_indices = list(self._compute_active())
            if not active_indices:
                return  # nothing to yield — should not happen in practice

            random.shuffle(active_indices)

            n = len(active_indices)
            if self.drop_last:
                n_batches = n // self.batch_size
                for i in range(n_batches):
                    start = i * self.batch_size
                    yield active_indices[start:start + self.batch_size]
            else:
                for i in range(0, n, self.batch_size):
                    batch = active_indices[i:i + self.batch_size]
                    yield batch

    def __len__(self) -> int:
        """Return the number of batches for the current epoch's active set."""
        active = self._compute_active()
        n = len(active)
        if self.drop_last:
            return n // self.batch_size
        return math.ceil(n / self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        """
        Set the current epoch for the underlying AFSS manager.
        Called by trainer at the start of each epoch.

        Args:
            epoch: The current epoch number.
        """
        self.afss.current_epoch = epoch


# ---------------------------------------------------------------------------
# Auto-tune: suggest AFSS hyperparameters based on dataset characteristics
# ---------------------------------------------------------------------------

def suggest_afss_params(
    num_images: int,
    batch_size: int = 16,
    epochs: int = 300,
    num_classes: int = 10,
    easy_thresh: float = 0.85,
    hard_thresh: float = 0.55,
) -> Dict:
    """
    Automatically recommend AFSS hyperparameters based on dataset characteristics.

    Core principle:
        Ensure that the *active set* (images participating per epoch) is large
        enough to form meaningful batches, while still providing a training speedup.
        A minimum active-set ratio of ~25% of the dataset is enforced.

    Args:
        num_images:    Total number of training images.
        batch_size:    Training batch size.
        epochs:        Total training epochs.
        num_classes:   Number of detection classes.
        easy_thresh:   Sufficiency threshold for Easy (higher = stricter).
        hard_thresh:   Sufficiency threshold for Hard (lower = stricter).

    Returns:
        Dict with recommended AFSS parameters and diagnostic info.
        Returns {"afss": False} with a warning if dataset is too small.
    """
    # ------------------------------------------------------------------
    # 1. Dataset scale classification
    # ------------------------------------------------------------------
    if num_images < 500:
        LOGGER.warning(
            "AFSS auto-tune: dataset too small (%d images). "
            "AFSS is NOT recommended — use afss=False for full training.",
            num_images,
        )
        return {"afss": False, "reason": "dataset_too_small"}

    # ------------------------------------------------------------------
    # 2. Warmup epochs
    #    - Small datasets need longer warmup for a stable baseline model.
    #    - Large datasets can start AFSS sooner.
    # ------------------------------------------------------------------
    warmup_epochs = max(10, min(50, round(num_images / 40)))

    # ------------------------------------------------------------------
    # 3. Sampling ratios — scale with 1/sqrt(N)
    #    More images → more redundancy → can skip more aggressively.
    # ------------------------------------------------------------------
    # Reference: COCO (118k images) uses easy=0.02, moderate=0.40
    # For smaller datasets, ratios should be much higher.
    scale = math.sqrt(118000 / max(num_images, 1))  # >1 for small datasets

    # Cap scale to avoid extreme values
    scale = min(scale, 8.0)

    easy_ratio = min(0.50, 0.02 * scale)      # COCO baseline 0.02
    moderate_ratio = min(0.90, 0.40 * math.sqrt(scale))  # COCO baseline 0.40

    # ------------------------------------------------------------------
    # 4. Estimate active set size (assumes typical post-warmup split:
    #    ~70% Easy, ~20% Moderate, ~10% Hard based on YOLO convergence)
    # ------------------------------------------------------------------
    est_easy_pct = 0.70
    est_mod_pct = 0.20
    est_hard_pct = 0.10

    n_easy = int(num_images * est_easy_pct)
    n_mod = int(num_images * est_mod_pct)
    n_hard = int(num_images * est_hard_pct)

    active = (
        n_hard
        + int(n_mod * moderate_ratio)
        + int(n_easy * easy_ratio)
    )
    active_ratio = active / num_images if num_images > 0 else 0

    # ------------------------------------------------------------------
    # 5. Enforce minimum active-set constraints
    # ------------------------------------------------------------------
    min_active_ratio = 0.25  # at least 25% of images per epoch
    min_active_batches = max(5, batch_size)  # enough for ≥5 batches ideally

    # Bump ratios if active set is too small
    while active_ratio < min_active_ratio or active < batch_size * min_active_batches:
        easy_ratio = min(0.80, easy_ratio * 1.15)
        moderate_ratio = min(0.95, moderate_ratio * 1.10)
        # Recalculate
        active = (
            n_hard
            + int(n_mod * moderate_ratio)
            + int(n_easy * easy_ratio)
        )
        active_ratio = active / num_images if num_images > 0 else 0
        # Safety: if already maxed out, break to avoid infinite loop
        if easy_ratio >= 0.80 and moderate_ratio >= 0.95:
            break

    # ------------------------------------------------------------------
    # 6. Update interval
    #    - Frequent enough to track learning, but not wasteful.
    #    - Eval cost ≈ 1 full pass; balance against training cost.
    # ------------------------------------------------------------------
    update_interval = max(3, min(20, round(num_images / 200)))

    # ------------------------------------------------------------------
    # 7. Round and format
    # ------------------------------------------------------------------
    easy_ratio = round(easy_ratio, 3)
    moderate_ratio = round(moderate_ratio, 3)
    easy_thresh = round(easy_thresh, 3)
    hard_thresh = round(hard_thresh, 3)

    # Effective speedup estimate (vs. full training)
    speedup = 1.0 / active_ratio if active_ratio > 0 else 1.0
    n_updates = max(1, (epochs - warmup_epochs) // update_interval) if epochs > warmup_epochs else 0

    config = {
        "afss": True,
        "afss_easy_thresh": easy_thresh,
        "afss_hard_thresh": hard_thresh,
        "afss_easy_ratio": easy_ratio,
        "afss_moderate_ratio": moderate_ratio,
        "afss_update_interval": update_interval,
        "afss_warmup_epochs": warmup_epochs,
        # Diagnostic (not passed to AFSSManager, for logging only)
        "_active_ratio": round(active_ratio * 100, 1),
        "_speedup": round(speedup, 2),
        "_num_updates": n_updates,
    }

    # ------------------------------------------------------------------
    # 8. Print recommendation summary
    # ------------------------------------------------------------------
    LOGGER.info("\n" + "=" * 60)
    LOGGER.info("  AFSS Auto-Tune Recommendations")
    LOGGER.info("=" * 60)
    LOGGER.info(f"  Dataset        : {num_images:,} images, {num_classes} classes")
    LOGGER.info(f"  Batch size     : {batch_size}")
    LOGGER.info(f"  Epochs         : {epochs}")
    LOGGER.info("-" * 60)
    LOGGER.info(f"  easy_thresh    : {easy_thresh}  (≥ this → Easy)")
    LOGGER.info(f"  hard_thresh    : {hard_thresh}  (< this → Hard)")
    LOGGER.info(f"  easy_ratio     : {easy_ratio:.1%}  (sample rate for Easy images)")
    LOGGER.info(f"  moderate_ratio : {moderate_ratio:.1%}  (sample rate for Moderate images)")
    LOGGER.info(f"  update_interval: {update_interval} epochs")
    LOGGER.info(f"  warmup_epochs  : {warmup_epochs} epochs")
    LOGGER.info("-" * 60)
    LOGGER.info(f"  Est. active set     : ~{active:,} / {num_images:,} ({active_ratio:.0%})")
    LOGGER.info(f"  Est. training speedup: ~{speedup:.1f}x per epoch")
    LOGGER.info(f"  Total AFSS updates : ~{n_updates} times during training")
    LOGGER.info("=" * 60 + "\n")

    return config
