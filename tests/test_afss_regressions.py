"""Regression tests for AFSS scheduling and evaluation fixes.

Run with: python -m unittest tests.test_afss_regressions -v
The manager tests also run without PyTorch. Integration tests require the normal
YOLO runtime and are skipped when PyTorch is unavailable.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch
except ModuleNotFoundError:
    torch = None


def load_manager_module():
    if torch is not None:
        from ultralytics.utils import afss
        return afss

    # AFSSManager itself only needs BatchSampler and LOGGER. Lightweight stubs
    # allow its pure Python/NumPy behavior to be tested in documentation environments.
    torch_stub = types.ModuleType("torch")
    utils_stub = types.ModuleType("torch.utils")
    data_stub = types.ModuleType("torch.utils.data")
    data_stub.BatchSampler = object
    utils_stub.data = data_stub
    torch_stub.utils = utils_stub
    sys.modules.setdefault("torch", torch_stub)
    sys.modules.setdefault("torch.utils", utils_stub)
    sys.modules.setdefault("torch.utils.data", data_stub)

    ultralytics_stub = types.ModuleType("ultralytics")
    ultralytics_utils_stub = types.ModuleType("ultralytics.utils")
    ultralytics_utils_stub.LOGGER = types.SimpleNamespace(
        warning=lambda *args, **kwargs: None,
        info=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
    )
    sys.modules["ultralytics"] = ultralytics_stub
    sys.modules["ultralytics.utils"] = ultralytics_utils_stub

    spec = importlib.util.spec_from_file_location("afss_under_test", ROOT / "ultralytics/utils/afss.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


afss = load_manager_module()
AFSSManager = afss.AFSSManager


class AFSSManagerRegressionTests(unittest.TestCase):
    def test_original_threshold_defaults(self):
        manager = AFSSManager(num_images=2)
        self.assertEqual(manager.easy_thresh, 0.85)
        self.assertEqual(manager.hard_thresh, 0.55)

    def test_dynamic_threshold_invalidates_cached_classes(self):
        manager = AFSSManager(
            num_images=2, warmup_epochs=0, total_epochs=10,
            progressive_ratio=False, dynamic_thresh=True,
            object_level=False, class_aware=False,
        )
        manager.sufficiency[:] = [0.90, 0.90]
        manager.sample_indices(0)
        self.assertIn(0, manager._easy_indices)
        manager.sample_indices(10)
        self.assertIn(0, manager._moderate_indices)
        self.assertNotIn(0, manager._easy_indices)

    def test_progressive_ratio_never_decreases_auto_tuned_base(self):
        manager = AFSSManager(
            num_images=2, warmup_epochs=0, total_epochs=10,
            easy_ratio=0.30, moderate_ratio=0.85,
            progressive_easy_max=0.15, progressive_mod_max=0.70,
        )
        manager.current_epoch = 0
        self.assertAlmostEqual(manager._get_dynamic_easy_ratio(), 0.30)
        self.assertAlmostEqual(manager._get_dynamic_moderate_ratio(), 0.85)
        manager.current_epoch = 10
        self.assertAlmostEqual(manager._get_dynamic_easy_ratio(), 0.30)
        self.assertAlmostEqual(manager._get_dynamic_moderate_ratio(), 0.85)

    def test_easy_quota_never_exceeds_target_for_single_sample(self):
        manager = AFSSManager(
            num_images=2, warmup_epochs=0, total_epochs=10,
            progressive_ratio=False, dynamic_thresh=False,
            object_level=False, class_aware=False,
        )
        manager.sufficiency[:] = 0.90
        manager.last_used_epoch[:] = -1  # every Easy image is due for forced review
        selected = manager.sample_indices(20)
        self.assertEqual(len(selected), 1)

    def test_easy_quota_fills_up_to_target(self):
        manager = AFSSManager(
            num_images=200, warmup_epochs=0, total_epochs=10,
            progressive_ratio=False, dynamic_thresh=False,
            object_level=False, class_aware=False,
        )
        manager.sufficiency[:] = 0.90
        manager.last_used_epoch[:] = 0  # nothing is due for forced review
        selected = manager.sample_indices(1)
        self.assertEqual(len(selected), max(1, int(200 * manager.easy_ratio)))

    def test_partial_metric_update_preserves_unevaluated_state(self):
        manager = AFSSManager(num_images=4, object_level=True, class_aware=True)
        all_indices = np.arange(4)
        manager.update_metrics(
            all_indices, np.full(4, 0.9), np.full(4, 0.8), 0,
            missed_small_flags=np.ones(4, dtype=bool),
            missed_rare_flags=np.zeros(4, dtype=bool),
            image_classes_list=[[0], [1], [2], [3]],
        )
        selected = np.array([1, 3])
        manager.update_metrics(
            selected, np.zeros(2), np.zeros(2), 1,
            missed_small_flags=np.zeros(2, dtype=bool),
            missed_rare_flags=np.ones(2, dtype=bool),
            image_classes_list=[[10], [11]],
        )
        np.testing.assert_allclose(manager.sufficiency, [0.8, 0.0, 0.8, 0.0])
        np.testing.assert_array_equal(manager.has_missed_small, [True, False, True, False])
        np.testing.assert_array_equal(manager.has_missed_rare, [False, True, False, True])
        self.assertEqual(manager.image_classes, [[0], [10], [2], [11]])


@unittest.skipIf(torch is None, "PyTorch is required for integration regressions")
class AFSSIntegrationRegressionTests(unittest.TestCase):
    def test_wrong_class_prediction_leaves_gt_unmatched(self):
        from ultralytics.models.yolo.detect.train import greedy_class_correct_match

        iou = torch.tensor([[0.95]])
        matched_gt, tp = greedy_class_correct_match(
            iou, torch.tensor([2]), torch.tensor([7]), iou_thresh=0.5,
        )
        self.assertEqual(tp, 0)
        self.assertNotIn(0, matched_gt)

    def test_class_correct_prediction_matches(self):
        from ultralytics.models.yolo.detect.train import greedy_class_correct_match

        iou = torch.tensor([[0.95]])
        matched_gt, tp = greedy_class_correct_match(
            iou, torch.tensor([2]), torch.tensor([2]), iou_thresh=0.5,
        )
        self.assertEqual(tp, 1)
        self.assertIn(0, matched_gt)

    def test_health_check_uses_scalar_fitness_and_falls_back(self):
        from ultralytics.engine.trainer import BaseTrainer

        original_loader = object()
        dummy = types.SimpleNamespace(
            afss_manager=types.SimpleNamespace(warmup_epochs=0),
            fitness=0.50,
            metrics={},
            train_loader=object(),
            _original_train_loader=original_loader,
        )
        BaseTrainer._check_afss_health(dummy, 11)  # establish baseline
        for epoch in (12, 13, 14):
            dummy.fitness = 0.40
            BaseTrainer._check_afss_health(dummy, epoch)
        self.assertIsNone(dummy.afss_manager)
        self.assertIs(dummy.train_loader, original_loader)


if __name__ == "__main__":
    unittest.main()
