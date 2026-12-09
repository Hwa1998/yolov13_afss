# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import math
import random
from copy import copy
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models import yolo
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER, RANK, TQDM
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import non_max_suppression
from ultralytics.utils.plotting import plot_images, plot_labels, plot_results
from ultralytics.utils.torch_utils import de_parallel, torch_distributed_zero_first


def greedy_class_correct_match(iou, gt_cls, pred_cls, iou_thresh=0.5):
    """Greedily match detections by IoU while requiring identical class labels."""
    iou = iou.clone()
    iou[gt_cls[:, None] != pred_cls[None, :]] = 0
    matched_gt, matched_pred = set(), set()
    while iou.numel():
        max_iou, max_idx = iou.flatten().max(0)
        if max_iou < iou_thresh:
            break
        gi, pi = max_idx.item() // iou.shape[1], max_idx.item() % iou.shape[1]
        if gi in matched_gt or pi in matched_pred:
            iou[gi, pi] = 0
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        iou[gi, pi] = 0
    return matched_gt, len(matched_pred)


class DetectionTrainer(BaseTrainer):
    """
    A class extending the BaseTrainer class for training based on a detection model.

    Example:
        ```python
        from ultralytics.models.yolo.detect import DetectionTrainer

        args = dict(model="yolo11n.pt", data="coco8.yaml", epochs=3)
        trainer = DetectionTrainer(overrides=args)
        trainer.train()
        ```
    """

    def build_dataset(self, img_path, mode="train", batch=None):
        """
        Build YOLO Dataset.

        Args:
            img_path (str): Path to the folder containing images.
            mode (str): `train` mode or `val` mode, users are able to customize different augmentations for each mode.
            batch (int, optional): Size of batches, this is for `rect`. Defaults to None.
        """
        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        """Construct and return dataloader."""
        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        with torch_distributed_zero_first(rank):  # init dataset *.cache only once if DDP
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        if getattr(dataset, "rect", False) and shuffle:
            LOGGER.warning("WARNING ⚠️ 'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
            shuffle = False
        workers = self.args.workers if mode == "train" else self.args.workers * 2
        return build_dataloader(dataset, batch_size, workers, shuffle, rank)  # return dataloader

    def preprocess_batch(self, batch):
        """Preprocesses a batch of images by scaling and converting to float."""
        batch["img"] = batch["img"].to(self.device, non_blocking=True).float() / 255
        if self.args.multi_scale:
            imgs = batch["img"]
            sz = (
                random.randrange(int(self.args.imgsz * 0.5), int(self.args.imgsz * 1.5 + self.stride))
                // self.stride
                * self.stride
            )  # size
            sf = sz / max(imgs.shape[2:])  # scale factor
            if sf != 1:
                ns = [
                    math.ceil(x * sf / self.stride) * self.stride for x in imgs.shape[2:]
                ]  # new shape (stretched to gs-multiple)
                imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)
            batch["img"] = imgs
        return batch

    def set_model_attributes(self):
        """Nl = de_parallel(self.model).model[-1].nl  # number of detection layers (to scale hyps)."""
        # self.args.box *= 3 / nl  # scale to layers
        # self.args.cls *= self.data["nc"] / 80 * 3 / nl  # scale to classes and layers
        # self.args.cls *= (self.args.imgsz / 640) ** 2 * 3 / nl  # scale to image size and layers
        self.model.nc = self.data["nc"]  # attach number of classes to model
        self.model.names = self.data["names"]  # attach class names to model
        self.model.args = self.args  # attach hyperparameters to model
        # TODO: self.model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device) * nc

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Return a YOLO detection model."""
        model = DetectionModel(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        """Returns a DetectionValidator for YOLO model validation."""
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return yolo.detect.DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def label_loss_items(self, loss_items=None, prefix="train"):
        """
        Returns a loss dict with labelled training loss items tensor.

        Not needed for classification but necessary for segmentation & detection
        """
        keys = [f"{prefix}/{x}" for x in self.loss_names]
        if loss_items is not None:
            loss_items = [round(float(x), 5) for x in loss_items]  # convert tensors to 5 decimal place floats
            return dict(zip(keys, loss_items))
        else:
            return keys

    def progress_string(self):
        """Returns a formatted string of training progress with epoch, GPU memory, loss, instances and size."""
        return ("\n" + "%11s" * (4 + len(self.loss_names))) % (
            "Epoch",
            "GPU_mem",
            *self.loss_names,
            "Instances",
            "Size",
        )

    def plot_training_samples(self, batch, ni):
        """Plots training samples with their annotations."""
        plot_images(
            images=batch["img"],
            batch_idx=batch["batch_idx"],
            cls=batch["cls"].squeeze(-1),
            bboxes=batch["bboxes"],
            paths=batch["im_file"],
            fname=self.save_dir / f"train_batch{ni}.jpg",
            on_plot=self.on_plot,
        )

    def plot_metrics(self):
        """Plots metrics from a CSV file."""
        plot_results(file=self.csv, on_plot=self.on_plot)  # save results.png

    def plot_training_labels(self):
        """Create a labeled training plot of the YOLO model."""
        boxes = np.concatenate([lb["bboxes"] for lb in self.train_loader.dataset.labels], 0)
        cls = np.concatenate([lb["cls"] for lb in self.train_loader.dataset.labels], 0)
        plot_labels(boxes, cls.squeeze(), names=self.data["names"], save_dir=self.save_dir, on_plot=self.on_plot)

    def auto_batch(self):
        """Get batch size by calculating memory occupation of model."""
        train_dataset = self.build_dataset(self.trainset, mode="train", batch=16)
        # 4 for mosaic augmentation
        max_num_obj = max(len(label["cls"]) for label in train_dataset.labels) * 4
        return super().auto_batch(max_num_obj)

    def compute_per_image_metrics(self, iou_thresh=0.5, conf_thresh=0.25):
        """
        Compute per-image precision and recall on the training set.

        Runs a lightweight inference pass (no augmentation, no backprop) using
        the EMA model to evaluate detection quality for each training image.
        Returns arrays of per-image precision and recall values.

        P1-3 (Object-level): Also tracks missed small/rare objects per image.
        P2-7 (BN sync): Optionally syncs BN running stats on full dataset before eval.
        P2-8 (Sample eval): Optionally evaluates on a random subset for large datasets.

        Args:
            iou_thresh: IoU threshold for matching predictions to GT (default 0.5).
            conf_thresh: Confidence threshold for NMS (default 0.25).

        Returns:
            Dict with keys:
                - indices: np.ndarray of image indices
                - precisions: np.ndarray of per-image precision
                - recalls: np.ndarray of per-image recall
                - missed_small_flags: np.ndarray (bool) — P1-3
                - missed_rare_flags: np.ndarray (bool) — P1-3
                - image_classes_list: List[List[int]] — P1-4
        """
        # Use EMA model for more stable predictions, fall back to main model
        model = self.ema.ema if self.ema else self.model
        model.eval()

        # Use cached eval dataset and loader to avoid rebuilding every AFSS update
        if not hasattr(self, '_afss_eval_loader') or self._afss_eval_loader is None:
            gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
            self._afss_eval_dataset = build_yolo_dataset(
                self.args, self.trainset, self.batch_size, self.data,
                mode="val", rect=False, stride=gs,
            )
            # Use fewer workers for eval to reduce spawn/kill overhead on Windows
            eval_workers = max(0, min(self.args.workers, 4))
            self._afss_eval_loader = build_dataloader(
                self._afss_eval_dataset, self.batch_size * 2,
                eval_workers, shuffle=False, rank=-1,
            )
        full_eval_loader = self._afss_eval_loader
        n_images = len(self._afss_eval_dataset)
        eval_workers = max(0, min(self.args.workers, 4))

        # P2-7: Sync BN running stats on full dataset to prevent drift
        bn_sync = getattr(self.args, "afss_bn_sync", False)
        if bn_sync:
            LOGGER.info("AFSS: Syncing BN running stats on full dataset...")
            model.train()  # BN needs train mode to update running stats
            with torch.no_grad():
                for batch in full_eval_loader:
                    batch = self.preprocess_batch(batch)
                    _ = model(batch["img"])  # forward only, updates BN stats
            model.eval()
            LOGGER.info("AFSS: BN stats synced.")

        # P1-3: Precompute class frequencies to identify rare classes
        # A class is "rare" if it appears in < 5% of images
        class_counts: Dict[int, int] = {}
        for label in self._afss_eval_dataset.labels:
            if "cls" in label and len(label["cls"]) > 0:
                unique_cls = set(int(c) for c in label["cls"].flatten())
                for c in unique_cls:
                    class_counts[c] = class_counts.get(c, 0) + 1
        rare_threshold = max(1, int(n_images * 0.05))
        rare_classes = {c for c, cnt in class_counts.items() if cnt < rare_threshold}

        # P2-8: Evaluate only a subset and return only those indices. Unevaluated
        # images must retain their previous state in AFSSManager.update_metrics().
        sample_eval = getattr(self.args, "afss_sample_eval", False)
        eval_sample_ratio = getattr(self.args, "afss_eval_sample_ratio", 0.2)
        sampled_eval = sample_eval and n_images > 2000
        if sampled_eval:
            n_eval = min(n_images, max(500, int(n_images * eval_sample_ratio)))
            eval_indices = np.sort(np.random.choice(n_images, n_eval, replace=False)).astype(np.int64)
            eval_subset = torch.utils.data.Subset(self._afss_eval_dataset, eval_indices.tolist())
            eval_subset.collate_fn = self._afss_eval_dataset.collate_fn
            eval_loader = build_dataloader(
                eval_subset, self.batch_size * 2, eval_workers, shuffle=False, rank=-1,
            )
            LOGGER.info(f"AFSS: Sampled evaluation on {n_eval}/{n_images} images "
                        f"({eval_sample_ratio:.0%}) for efficiency.")
        else:
            eval_indices = np.arange(n_images, dtype=np.int64)
            eval_loader = full_eval_loader

        # Initialize result arrays (for ALL images; unevaluated ones keep old values)
        precisions = np.zeros(n_images, dtype=np.float32)
        recalls = np.zeros(n_images, dtype=np.float32)
        # P1-3: Object-level flags
        missed_small_flags = np.zeros(n_images, dtype=bool)
        missed_rare_flags = np.zeros(n_images, dtype=bool)
        # P1-4: Image classes
        image_classes_list: List[List[int]] = [[] for _ in range(n_images)]

        # P1-3: small object area threshold
        small_area_ratio = getattr(self.args, "afss_small_area_ratio", 0.02)

        seen = 0
        with torch.no_grad():
            pbar = TQDM(eval_loader, desc="AFSS: Computing per-image metrics")
            for batch in pbar:
                batch = self.preprocess_batch(batch)
                preds = model(batch["img"])

                # Parse model output based on head type
                preds_nms = None  # will be set below

                if isinstance(preds, dict):
                    # Detect_NMSFree: dict where "one2one" = (decoded_tensor, raw_features)
                    # decoded_tensor shape: (batch, 4*reg_max + nc, num_anchors) in raw DFL format
                    one2one = preds["one2one"]
                    if isinstance(one2one, (tuple, list)):
                        one2one = one2one[0]  # extract the decoded tensor
                    # Use the head's decode_bboxes to get xywh boxes (applies DFL + anchor decode)
                    model_head = de_parallel(self.model).model[-1]
                    box_raw, cls_raw = one2one.split((model_head.reg_max * 4, model_head.nc), 1)
                    dbox = model_head.decode_bboxes(box_raw)  # xywh pixel coords, shape (batch, 4, A)
                    # Combine decoded boxes with class logits (sigmoid applied by NMS)
                    decoded_preds = torch.cat((dbox, cls_raw.sigmoid()), 1)  # (batch, 4+nc, A)
                    # Apply standard NMS to get xyxy boxes
                    preds_nms = non_max_suppression(
                        decoded_preds,
                        conf_thresh,
                        iou_thres=0.5,
                        multi_label=True,
                        agnostic=self.args.single_cls,
                        max_det=self.args.max_det,
                    )
                else:
                    if isinstance(preds, (list, tuple)):
                        preds = preds[0]
                    # Standard Detect: apply NMS, output [x1,y1,x2,y2,conf,cls]
                    preds_nms = non_max_suppression(
                        preds,
                        conf_thresh,
                        iou_thres=0.5,
                        multi_label=True,
                        agnostic=self.args.single_cls,
                        max_det=self.args.max_det,
                    )

                # Map batch-local positions back to global dataset indices. This is
                # essential when eval_loader iterates over a Subset.
                for si, pred in enumerate(preds_nms):
                    local_idx = seen + si
                    if local_idx >= len(eval_indices):
                        break
                    img_idx = int(eval_indices[local_idx])

                    # Get GT for this image (move to GPU to match pred_boxes device)
                    device = batch["img"].device
                    batch_idx_mask = batch["batch_idx"] == si
                    gt_cls = batch["cls"][batch_idx_mask].squeeze(-1).to(device)
                    gt_bboxes = batch["bboxes"][batch_idx_mask].to(device)

                    n_gt = len(gt_cls)
                    n_pred = len(pred)

                    # P1-4: Record which classes this image contains
                    image_classes_list[img_idx] = [int(c) for c in gt_cls.cpu().numpy()]

                    if n_gt == 0 and n_pred == 0:
                        # No objects, no predictions -> perfect
                        precisions[img_idx] = 1.0
                        recalls[img_idx] = 1.0
                    elif n_gt == 0:
                        # No GT but predictions exist -> precision=0, recall=1 (vacuously)
                        precisions[img_idx] = 0.0
                        recalls[img_idx] = 1.0
                    elif n_pred == 0:
                        # GT exists but no predictions -> precision=1 (vacuously), recall=0
                        precisions[img_idx] = 1.0
                        recalls[img_idx] = 0.0
                        # P1-3: All GT are missed — check for small/rare
                        img_h, img_w = batch["img"].shape[2:]
                        img_area = img_h * img_w
                        for gi in range(n_gt):
                            gt_w = float(gt_bboxes[gi, 2]) * img_w
                            gt_h = float(gt_bboxes[gi, 3]) * img_h
                            gt_area = gt_w * gt_h
                            if gt_area / img_area < small_area_ratio:
                                missed_small_flags[img_idx] = True
                            if int(gt_cls[gi]) in rare_classes:
                                missed_rare_flags[img_idx] = True
                    else:
                        # Convert both to xyxy for IoU
                        pred_boxes = pred[:, :4]  # already xyxy from NMS
                        # GT boxes are in normalized xywh, convert to pixel xyxy
                        img_h, img_w = batch["img"].shape[2:]
                        gt_xyxy = gt_bboxes.clone()
                        # xywh -> xyxy
                        gt_xyxy[:, 0] = (gt_bboxes[:, 0] - gt_bboxes[:, 2] / 2) * img_w
                        gt_xyxy[:, 1] = (gt_bboxes[:, 1] - gt_bboxes[:, 3] / 2) * img_h
                        gt_xyxy[:, 2] = (gt_bboxes[:, 0] + gt_bboxes[:, 2] / 2) * img_w
                        gt_xyxy[:, 3] = (gt_bboxes[:, 1] + gt_bboxes[:, 3] / 2) * img_h

                        # A wrong-class prediction leaves its GT unmatched, allowing
                        # missed small/rare objects to be flagged below.
                        iou = box_iou(gt_xyxy, pred_boxes)
                        matched_gt, tp = greedy_class_correct_match(
                            iou, gt_cls, pred[:, 5], iou_thresh=iou_thresh,
                        )

                        fp = n_pred - tp
                        fn = n_gt - tp

                        precisions[img_idx] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                        recalls[img_idx] = tp / (tp + fn) if (tp + fn) > 0 else 0.0

                        # P1-3: Check missed GT objects for small/rare
                        img_area = img_h * img_w
                        for gi in range(n_gt):
                            if gi not in matched_gt:
                                # This GT was missed — check if small or rare
                                gt_w = float(gt_bboxes[gi, 2]) * img_w
                                gt_h = float(gt_bboxes[gi, 3]) * img_h
                                gt_area = gt_w * gt_h
                                if gt_area / img_area < small_area_ratio:
                                    missed_small_flags[img_idx] = True
                                if int(gt_cls[gi]) in rare_classes:
                                    missed_rare_flags[img_idx] = True

                seen += len(preds_nms)

        model.train()
        # Return compact, index-aligned arrays. Unevaluated images are omitted so
        # AFSSManager preserves their previous precision/recall/flags/classes.
        selected = eval_indices
        return {
            "indices": selected,
            "precisions": precisions[selected],
            "recalls": recalls[selected],
            "missed_small_flags": missed_small_flags[selected],
            "missed_rare_flags": missed_rare_flags[selected],
            "image_classes_list": [image_classes_list[int(i)] for i in selected],
            "rare_classes": rare_classes,
        }
