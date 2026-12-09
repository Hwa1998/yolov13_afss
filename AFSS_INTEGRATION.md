# AFSS 防遗忘采样策略集成记录

> **论文参考**: "Does YOLO Really Need to See Every Training Image in Every Epoch?" (CVPR 2026)
>
> **核心思想**: 通过评估每张训练图像的学习充分性 S_i = min(P_i, R_i)，将图像分为 Easy / Moderate / Hard 三级，并按差异化策略采样参与训练，从而在不损失精度的前提下加速训练（约 1.5x）。
>
> **本项目扩展**: 在原论文基础上引入 P0-P2 三阶段优化（渐进式比例、动态阈值、对象级充分性、类别感知、多次自适应、自动回退、BN 同步、采样评估），解决中小数据集适配与深度特征精修不足的问题。

---

## 文件变更总览

| 文件 | 操作 | 行号范围 | 说明 |
|------|------|----------|------|
| `ultralytics/utils/afss.py` | **新建** | 1-803 | AFSS 核心管理器（含 P0-P2 优化）+ 自定义 BatchSampler + 参数自动推荐 |
| `ultralytics/engine/trainer.py` | **修改** | 150, 292-391, 424-466, 499-513, 600-642 | 训练循环集成 AFSS（含 P0-P2 参数传递、自动回退 `_check_afss_health`） |
| `ultralytics/models/yolo/detect/train.py` | **修改** | 8, 12, 16-18, 156-407 | 新增 `compute_per_image_metrics()` 方法（返回 dict，支持 P1-3/P1-4/P2-7/P2-8） |
| `ultralytics/data/build.py` | **修改** | 135, 145-146, 154-164 | `build_dataloader` 支持自定义 `batch_sampler` |
| `ultralytics/cfg/default.yaml` | **修改** | 36-60 | 新增 23 个 AFSS 配置参数（8 个基础 + 15 个 P0-P2 优化选项） |

---

## 1. 新建文件: `ultralytics/utils/afss.py`

**目的**: 实现 AFSS 的核心算法逻辑，包括图像充分性评估、三级分类、差异化采样，以及 P0-P2 优化（渐进式比例、动态阈值、对象级充分性、类别感知、多次自适应）。

### 1.1 `AFSSManager` 类 (L42-L564)

管理每张训练图像的学习状态，决定哪些图像参与当前 epoch 的训练。

#### 构造函数 `__init__` (L50-L160)

新增 14 个 P0-P2 优化参数（`total_epochs`、`progressive_ratio`、`dynamic_thresh`、`object_level`、`class_aware`、`multi_adapt`、`progressive_easy_max`、`progressive_mod_max`、`dynamic_thresh_max_easy`、`dynamic_thresh_max_hard`、`small_area_ratio`、`weak_class_thresh`、`num_classes`），同时初始化：

- **P1-3 对象级状态**: `has_missed_small`、`has_missed_rare`（numpy bool 数组）
- **P1-4 类别状态**: `image_classes`（每图包含的类别列表）、`_weak_classes`（弱势类别集合）
- **基准值缓存**: `_base_easy_ratio`、`_base_moderate_ratio`、`_base_easy_thresh`、`_base_hard_thresh`（供渐进式/动态阈值计算起点）
- **P1-5 多次自适应计数器**: `_adapt_count`

#### 方法总览

| 方法 | 行号 | 功能 |
|------|------|------|
| `__init__` | L50-L160 | 初始化所有图像为 Hard（sufficiency=0）+ P0-P2 配置 + 对象级/类别状态 |
| `_compute_progress` | L162-L167 | **P0-1/P0-2 内部**: 计算训练进度 `progress = (epoch - warmup) / (total - warmup)`，范围 [0, 1] |
| `_get_dynamic_easy_thresh` | L169-L174 | **P0-2**: 返回当前 easy_thresh，从 `_base_easy_thresh` 渐进升到 `dynamic_thresh_max_easy` |
| `_get_dynamic_hard_thresh` | L176-L181 | **P0-2**: 返回当前 hard_thresh，从 `_base_hard_thresh` 渐进升到 `dynamic_thresh_max_hard` |
| `_get_dynamic_easy_ratio` | L183-L188 | **P0-1**: 返回当前 easy_ratio，从 `easy_ratio` 渐进升到 `progressive_easy_max` |
| `_get_dynamic_moderate_ratio` | L190-L195 | **P0-1**: 返回当前 moderate_ratio，从 `moderate_ratio` 渐进升到 `progressive_mod_max` |
| `update_metrics` | L197-L244 | 更新 P/R/S_i + **P1-3** 对象级 flags + **P1-4** 类别信息 + 重算 weak_classes |
| `_compute_weak_classes` | L246-L260 | **P1-4 内部**: 计算每个类别的平均充分性，S_c < `weak_class_thresh` 的类归为弱势类 |
| `classify_images` | L262-L301 | 分级：**P0-2** 动态阈值 + **P1-3** 对象级降级（漏检小/罕见目标的不判 Easy） |
| `sample_indices` | L303-L421 | **核心采样**: **P0-1** 渐进比例 + **P1-4** 弱势类强制纳入 + 三级策略 |
| `should_update` | L423-L438 | 判断是否到达更新节点（warmup 后每 `update_interval` epoch） |
| `mark_used` | L440-L450 | 标记图像在指定 epoch 被使用 |
| `get_stats` | L452-L474 | 返回分布统计 + **当前动态阈值/比例/弱势类数量**（供日志输出） |
| `adapt_ratios` | L476-L564 | **自适应调参**: **P1-5** 支持多次（每 3 周期重算），基于真实分布调整基准比例 |

#### 三级采样策略 (`sample_indices`, L303-L421)

- **Hard 图像**: 100% 全量参与
- **Moderate 图像**: 渐进式比例 ~40%→70%（P0-1）= 强制覆盖（超过 3 epoch 未参与）+ 随机补充
- **Easy 图像**: 渐进式比例 ~2%→15%（P0-1）= 强制复习（超过 10 epoch 未参与）+ 随机多样性
- **P1-4 弱势类别**: 含弱势类的图像从 Easy/Moderate 池中强制选入，即使整体 S_i 高
- **Warmup 期间**（前 `warmup_epochs` epoch）: 所有图像 100% 参与，不启用 AFSS

#### 自适应调参 (`adapt_ratios`, L476-L564)

- **触发时机**: 首次 AFSS 更新后；**P1-5** 开启时每 3 个评估周期重新调整（通过 `_adapt_count % 3 == 0` 控制）
- **目的**: 利用真实 Easy/Moderate/Hard 分布修正 `_base_easy_ratio` / `_base_moderate_ratio`（渐进式比例的起点）
- **算法**:
  1. 获取实际分布: `n_easy`, `n_moderate`, `n_hard`
  2. 计算当前活跃集: `active = n_hard + n_mod × base_moderate_ratio + n_easy × base_easy_ratio`
  3. 约束: 活跃集 ≥ 25% 且 ≥ `batch_size × 16`
  4. 不满足约束时迭代提升 `base_easy_ratio`（×1.15，上限 0.80）和 `base_moderate_ratio`（×1.10，上限 0.95）
  5. 同步 `easy_ratio` / `moderate_ratio` 为调整后的基准值
- **返回**: 调参信息 dict（含 `adapt_count`、新旧比例、活跃集大小），未变化时返回 `None`

### 1.2 `AFSSBatchSampler` 类 (L567-L641)

兼容 Ultralytics `InfiniteDataLoader` / `_RepeatSampler` 的自定义 BatchSampler。

| 方法 | 行号 | 功能 |
|------|------|------|
| `__init__` | L577-L589 | 初始化，含 epoch 缓存机制避免重复调用 `sample_indices` |
| `_compute_active` | L591-L597 | 仅在 epoch 变化时重新计算活跃索引 |
| `__iter__` | L599-L623 | **无限循环生成器**，适配 `_RepeatSampler` 只调用一次 `iter()` 的机制 |
| `__len__` | L625-L631 | 返回当前 epoch 的批次数 |
| `set_epoch` | L633-L641 | 设置当前 epoch |

**关键设计**: Ultralytics 的 `_RepeatSampler` 仅调用 `iter(sampler)` 一次并 `yield from` 永久循环。因此 `AFSSBatchSampler.__iter__()` 必须使用 `while True` 无限循环，在循环内部检测 epoch 变化并重新计算活跃集，确保每个 epoch 的采样策略不同。

### 1.3 `suggest_afss_params()` 函数 (L648-L803)

根据数据集特征自动推荐 AFSS 超参数的工具函数。

**输入参数**: `num_images`（训练图像数）、`batch_size`、`epochs`、`num_classes`、`easy_thresh`、`hard_thresh`

**核心算法**:

| 参数 | 计算公式 | 设计思路 |
|------|---------|--------|
| `warmup_epochs` | `max(10, min(50, N/40))` | 小数据集需更长 warmup 建立稳定模型 |
| `easy_ratio` | `0.02 × √(118k/N)`，上限 0.50 | 参照 COCO 基准，数据越少→采样越保守 |
| `moderate_ratio` | `0.40 × √(√(118k/N))`，上限 0.90 | 中等难度图像也需保守采样 |
| `update_interval` | `max(3, min(20, N/200))` | 平衡评估开销与更新频率 |

**强制约束**:
- 活跃集占比 ≥ 25%（不够则自动提升采样比例）
- 活跃集张数 ≥ `batch_size × 5`
- 若 `num_images < 500`，直接返回 `{"afss": False}` 并警告数据集太小

**输出**: 包含推荐参数的 dict，含诊断信息 `_active_ratio`（活跃集占比）、`_speedup`（预估加速比）、`_num_updates`（总更新次数）。

> **注意**: `suggest_afss_params()` 只计算基础 8 个参数；P0-P2 优化参数由 `default.yaml` 默认值控制，不参与自动推荐。

---

## 2. 修改文件: `ultralytics/engine/trainer.py`

**目的**: 在 BaseTrainer 的训练循环中集成 AFSS 采样逻辑，包含 P0-P2 优化参数传递和 P0-6 自动回退机制。共 5 处修改。

### 2.1 初始化 AFSS 管理器属性 (L150)

```python
# AFSS (Anti-Forgetting Sampling Strategy)
self.afss_manager = None
```

**位置**: `BaseTrainer.__init__()` 方法内部  
**目的**: 为所有 Trainer 实例添加 `afss_manager` 属性，默认 `None` 表示不启用 AFSS，保证向后兼容。

### 2.2 AFSS 初始化 + 重建 DataLoader (L292-L391)

```python
if getattr(self.args, "afss", False) and RANK in {-1, 0}:
    from ultralytics.utils.afss import AFSSManager, AFSSBatchSampler, suggest_afss_params
    from ultralytics.data.build import build_dataloader as _build_dataloader

    n_train_images = len(self.train_loader.dataset)

    # --- Auto-tune or manual parameters ---
    if getattr(self.args, "afss_auto_tune", False):
        # 自动推荐模式：根据数据集特征计算基础参数
        nc = ...  # 从 dataset.data 或 model.nc 获取类别数
        tuned = suggest_afss_params(
            num_images=n_train_images, batch_size=batch_size,
            epochs=self.epochs, num_classes=nc, ...
        )
        if not tuned.get("afss", True):
            self.afss_manager = None  # 数据集太小，禁用
        else:
            easy_thresh = tuned["afss_easy_thresh"]
            # ... 其他基础参数从 tuned 覆盖 ...
    else:
        # 手动模式：使用用户传入或默认参数
        easy_thresh = getattr(self.args, "afss_easy_thresh", 0.8)
        # ... 其他基础参数 ...

    # 初始化 AFSSManager（含 P0-P2 优化参数）
    self.afss_manager = AFSSManager(
        num_images=n_train_images,
        easy_thresh=easy_thresh, hard_thresh=hard_thresh,
        easy_ratio=easy_ratio, moderate_ratio=moderate_ratio,
        update_interval=update_interval, warmup_epochs=warmup_epochs,
        # P0-P2 optimization params (从 args 读取，default.yaml 提供默认值)
        total_epochs=self.epochs,
        progressive_ratio=getattr(self.args, "afss_progressive_ratio", True),
        dynamic_thresh=getattr(self.args, "afss_dynamic_thresh", True),
        object_level=getattr(self.args, "afss_object_level", True),
        class_aware=getattr(self.args, "afss_class_aware", True),
        multi_adapt=getattr(self.args, "afss_multi_adapt", True),
        progressive_easy_max=getattr(self.args, "afss_progressive_easy_max", 0.15),
        progressive_mod_max=getattr(self.args, "afss_progressive_mod_max", 0.70),
        dynamic_thresh_max_easy=getattr(self.args, "afss_dynamic_thresh_max_easy", 0.92),
        dynamic_thresh_max_hard=getattr(self.args, "afss_dynamic_thresh_max_hard", 0.50),
        small_area_ratio=getattr(self.args, "afss_small_area_ratio", 0.02),
        weak_class_thresh=getattr(self.args, "afss_weak_class_thresh", 0.7),
        num_classes=nc,
    )
    afss_batch_sampler = AFSSBatchSampler(
        afss_manager=self.afss_manager, batch_size=batch_size, drop_last=False,
    )
    # P0-6: 保存原始 train_loader 用于自动回退
    self._original_train_loader = self.train_loader
    # 重建 train_loader 使用 AFSS batch sampler
    self.train_loader = _build_dataloader(
        self.train_loader.dataset, batch=batch_size, workers=self.args.workers,
        shuffle=False, rank=LOCAL_RANK, batch_sampler=afss_batch_sampler,
    )
    LOGGER.info(f"AFSS enabled: ... progressive_ratio=..., dynamic_thresh=..., "
                f"object_level=..., class_aware=..., multi_adapt=...")
```

**位置**: `BaseTrainer._setup_train()` 方法内部，在原始 `train_loader` 创建之后  
**目的**:
- 支持两种模式：`afss_auto_tune=True` 自动推荐 vs 手动设置参数
- 自动推荐模式会调用 `suggest_afss_params()`，根据数据集规模、batch size、epochs 计算基础参数
- 若自动推荐判定数据集太小（<500 张），自动禁用 AFSS 并打印警告
- **P0-P2 优化参数**通过 `getattr(self.args, ...)` 从配置读取，由 `default.yaml` 提供默认值
- **P0-6 回退准备**: 保存 `self._original_train_loader`，供 `_check_afss_health` 在性能下降时恢复全量训练
- 日志输出所有 P0-P2 开关状态（progressive_ratio / dynamic_thresh / object_level / class_aware / multi_adapt）

### 2.3 新增 `_check_afss_health` 方法 (L424-L466) — P0-6 自动回退

```python
def _check_afss_health(self, epoch: int):
    """
    P0-6: Monitor AFSS performance and auto-disable if validation mAP degrades.

    Tracks validation mAP relative to the baseline established when AFSS first
    activated. If mAP drops below 98% of baseline for 3 consecutive checks,
    AFSS is automatically disabled and training falls back to full-data mode.
    """
    if not hasattr(self, "afss_manager") or self.afss_manager is None:
        return
    # 仅在 AFSS 激活一段时间后检查
    if epoch < self.afss_manager.warmup_epochs + 10:
        return
    current_map = self.metrics.get("fitness", 0) if hasattr(self, "metrics") else 0
    if current_map <= 0:
        return  # 尚未做验证
    if not hasattr(self, "_afss_baseline_map"):
        self._afss_baseline_map = current_map
        self._afss_bad_epochs = 0
        return
    # 性能低于基线 98% → 计入坏 epoch
    if current_map < self._afss_baseline_map * 0.98:
        self._afss_bad_epochs += 1
        LOGGER.warning(f"AFSS Health: val fitness {current_map:.4f} below baseline "
                       f"{self._afss_baseline_map:.4f} (bad epochs: {self._afss_bad_epochs}/3)")
        if self._afss_bad_epochs >= 3:
            LOGGER.warning("AFSS Health: Auto-disabling AFSS — validation performance degraded. "
                           "Falling back to full-data training.")
            self.afss_manager = None  # 关闭 AFSS
            if hasattr(self, "_original_train_loader") and self._original_train_loader is not None:
                self.train_loader = self._original_train_loader  # 恢复全量训练
    else:
        self._afss_bad_epochs = 0
        self._afss_baseline_map = max(self._afss_baseline_map, current_map)  # 更新基线
```

**位置**: `BaseTrainer` 类内部，`_setup_train` 与 `_do_train` 之间
**目的**: **P0-6 自动回退机制** — 监控验证集 fitness，连续 3 次低于基线 98% 时自动关闭 AFSS 并恢复 `_original_train_loader`，无需人工干预。

### 2.4 Epoch 开始时更新 AFSS 状态 (L499-L513)

```python
# AFSS: set current epoch for sampler
if self.afss_manager:
    self.afss_manager.current_epoch = epoch
...
# AFSS: recalculate nb since active set size changes
nb = len(self.train_loader)  # number of batches (may change with AFSS)
```

**位置**: `BaseTrainer._do_train()` 方法内部，每个 epoch 循环开始处（`on_train_epoch_start` 回调之后）  
**目的**:
- 将当前 epoch 通知 AFSS 管理器，使采样器知道当前是哪个 epoch（P0-1/P0-2 渐进式计算依赖此值）
- 重新计算 `nb`（批次数），因为 AFSS 采样后活跃集大小会变化，影响进度条显示和 warmup 步数计算

### 2.5 Epoch 结束时更新图像充分性 + 自适应调参 + 健康检查 (L600-L642)

```python
# AFSS: Update per-image learning sufficiency
if self.afss_manager and hasattr(self, "compute_per_image_metrics"):
    if self.afss_manager.should_update(epoch + 1):
        LOGGER.info(f"\nAFSS: Updating image states at epoch {epoch + 1}...")
        results = self.compute_per_image_metrics()  # 返回 dict（P1-3/P1-4/P2-8）
        # 解包 dict 传给 update_metrics
        self.afss_manager.update_metrics(
            image_indices=results["indices"],
            precisions=results["precisions"],
            recalls=results["recalls"],
            current_epoch=epoch,
            missed_small_flags=results.get("missed_small_flags"),    # P1-3
            missed_rare_flags=results.get("missed_rare_flags"),      # P1-3
            image_classes_list=results.get("image_classes_list"),    # P1-4
        )
        stats = self.afss_manager.get_stats()
        LOGGER.info(
            f"AFSS: Easy={stats['easy']}({stats['easy_pct']:.1f}%) "
            f"Moderate={stats['moderate']}({stats['moderate_pct']:.1f}%) "
            f"Hard={stats['hard']}({stats['hard_pct']:.1f}%) "
            f"MeanS={stats['mean_sufficiency']:.3f} "
            f"[thresh E={stats['cur_easy_thresh']:.2f} H={stats['cur_hard_thresh']:.2f} "
            f"ratio E={stats['cur_easy_ratio']:.3f} M={stats['cur_moderate_ratio']:.3f} "
            f"weak_cls={stats['weak_classes']}]"
        )

        # AFSS: Adapt ratios based on real distribution (P1-5: multi-round)
        adapt_info = self.afss_manager.adapt_ratios(self.batch_size)
        if adapt_info:
            LOGGER.info(
                f"AFSS: Adapted ratios (adapt #{adapt_info.get('adapt_count', '?')}) "
                f"based on real distribution (Easy {adapt_info['n_easy']}, ...)\n"
                f"  easy_ratio: {adapt_info['old_easy_ratio']:.3f} → {adapt_info['new_easy_ratio']:.3f}\n"
                f"  moderate_ratio: ... → ...\n"
                f"  active set: ... / ... (...)"
            )

# P0-6: Auto-fallback — disable AFSS if validation mAP degrades
if self.afss_manager and getattr(self.args, "afss_auto_fallback", True):
    self._check_afss_health(epoch)
```

**位置**: `BaseTrainer._do_train()` 方法内部，每个 epoch 的 batch 循环结束后、Scheduler 更新前  
**目的**:
- 通过 `should_update()` 判断是否到达更新节点（warmup 后每 `update_interval` epoch）
- 调用 `compute_per_image_metrics()` 对训练集做一轮轻量推理，返回 **dict**（含 P1-3 对象级 flags、P1-4 类别列表）
- 将结果传入 `AFSSManager.update_metrics()` 更新每张图的 P/R/S_i + 对象级 flags + 类别信息
- 日志输出 Easy/Moderate/Hard 分布、平均充分性、**当前动态阈值/比例/弱势类数量**（P0-1/P0-2/P1-4 可观测性）
- **P1-5 多次自适应**: 调用 `adapt_ratios()`，日志含 `adapt #N` 计数，首次 + 每 3 周期重复
- **P0-6 健康检查**: 每轮 AFSS 更新后调用 `_check_afss_health(epoch)`，性能下降自动回退

---

## 3. 修改文件: `ultralytics/models/yolo/detect/train.py`

**目的**: 在 `DetectionTrainer` 中新增 `compute_per_image_metrics()` 方法，为 AFSS 提供每图 P/R 数据，并支持 P1-3 对象级追踪、P1-4 类别追踪、P2-7 BN 同步、P2-8 采样评估。

### 3.1 新增/确认 import (L8, L12, L16-L18)

```python
import numpy as np                                          # L8
from ultralytics.data import build_dataloader, build_yolo_dataset  # L12
from ultralytics.utils import LOGGER, RANK, TQDM            # L16
from ultralytics.utils.metrics import box_iou               # L17
from ultralytics.utils.ops import non_max_suppression       # L18
from ultralytics.utils.torch_utils import de_parallel       # L20
```

**目的**: `numpy` 用于 per-image 数组；`build_dataloader`/`build_yolo_dataset` 构建评估数据集；`box_iou` 做 IoU 匹配；`non_max_suppression` 后处理；`de_parallel` 获取模型 stride；`TQDM` 进度条；`RANK` 多进程兼容。

### 3.2 新增 `compute_per_image_metrics()` 方法 (L156-L407)

```python
def compute_per_image_metrics(self, iou_thresh=0.5, conf_thresh=0.25):
```

**位置**: `DetectionTrainer` 类内部  
**目的**: 对训练集做一轮轻量推理（无增强、无反向传播），计算每张图的 Precision 和 Recall，并追踪对象级漏检和类别信息。

**返回格式**: **dict**（P1-3/P1-4 扩展后从 tuple 改为 dict）

| 键 | 类型 | 说明 |
|----|------|------|
| `indices` | `np.ndarray` | 图像索引 |
| `precisions` | `np.ndarray(float32)` | 每图 Precision |
| `recalls` | `np.ndarray(float32)` | 每图 Recall |
| `missed_small_flags` | `np.ndarray(bool)` | **P1-3** 漏检小目标（面积 < 图像面积 × `afss_small_area_ratio`） |
| `missed_rare_flags` | `np.ndarray(bool)` | **P1-3** 漏检罕见类目标（类别出现频率 < 5% 图像） |
| `image_classes_list` | `List[List[int]]` | **P1-4** 每图包含的 GT 类别列表 |
| `rare_classes` | `set` | 罕见类别集合（诊断用） |

**工作流程**:

1. **L181-L198 (EMA 模型 + 评估数据集缓存)**:
   - 使用 EMA 模型（更稳定的预测），切换为 eval 模式
   - 构建 val-mode 数据集（无增强、`rect=False`），用 2x batch_size 的 DataLoader
   - **评估缓存**: `_afss_eval_loader` 首次创建后复用，避免每次更新重复扫描标签缓存

2. **L201-L211 (P2-7 BN 统计量同步, 可选)**:
   - `afss_bn_sync=True` 时，先在全量数据上做一次前向（`model.train()` 模式更新 BN running stats），再切回 eval
   - 防止活跃集偏斜导致的 BN 漂移

3. **L213-L222 (P1-3 罕见类预计算)**:
   - 统计每个类别出现在多少张图像中
   - 出现频率 < 5% 图像的类别归为 `rare_classes`

4. **L224-L235 (P2-8 采样评估, 可选)**:
   - `afss_sample_eval=True` 且 `n_images > 2000` 时，只评估随机 20% 子集（`afss_eval_sample_ratio`）
   - 未评估的图像沿用上次分级的 P/R/flags

5. **L237-L247 (结果数组初始化)**:
   - 为**所有图像**初始化数组（未评估的保持 0/False）
   - `missed_small_flags`、`missed_rare_flags`（P1-3）、`image_classes_list`（P1-4）

6. **L249-L395 (逐 batch 推理 + P/R 计算)**:
   - **L259-L280 (NMSFree 检测头处理)**: `Detect_NMSFree` 输出 `{"one2one": (decoded_tensor, raw_features)}`，提取 decoded_tensor，用 `model_head.decode_bboxes()` 解码 DFL 得 xywh，拼类别 sigmoid 后 `non_max_suppression`
   - **L281-L290 (标准 Detect 检测头处理)**: 输出已是 `(batch, 4+nc, A)` 格式，直接 `non_max_suppression`
   - **L292-L394 (逐图像 P/R + 对象级追踪)**:
     - P2-8: 跳过不在评估子集的图像
     - P1-4: 记录该图包含的 GT 类别到 `image_classes_list[img_idx]`
     - 提取 GT（归一化 xywh → 像素 xyxy），迁移到 GPU
     - 贪心 IoU 匹配（阈值 0.5），统计 TP / FP / FN，考虑类别匹配
     - P1-3: 对每个漏检 GT（FN），若面积 < 图像面积 × `small_area_ratio` → `missed_small_flags=True`；若类别 ∈ `rare_classes` → `missed_rare_flags=True`
     - 边界情况: 无 GT 无预测 → P=R=1；有 GT 无预测 → P=1, R=0

7. **L397-L407 (恢复 + 返回)**:
   - 恢复模型为 train 模式
   - 返回 dict（含 7 个键）

---

## 4. 修改文件: `ultralytics/data/build.py`

**目的**: 让 `build_dataloader()` 支持传入自定义 `batch_sampler`，使 AFSS 采样器能替换默认的 shuffle + batch_size 方式。

### 4.1 函数签名新增参数 (L135)

```python
def build_dataloader(dataset, batch, workers, shuffle=True, rank=-1, batch_sampler=None):
```

**位置**: 函数定义行  
**改动**: 新增 `batch_sampler=None` 可选参数  
**目的**: 向后兼容，默认 `None` 时行为不变。

### 4.2 新增 batch_sampler 分支 (L154-L164)

```python
if batch_sampler is not None:
    return InfiniteDataLoader(
        dataset=dataset,
        batch_sampler=batch_sampler,
        num_workers=nw,
        pin_memory=PIN_MEMORY,
        collate_fn=getattr(dataset, "collate_fn", None),
        worker_init_fn=seed_worker,
        generator=generator,
    )
```

**位置**: `build_dataloader()` 函数内部，`sampler` 创建之前  
**目的**: 当传入 `batch_sampler` 时，直接使用它创建 `InfiniteDataLoader`，跳过默认的 shuffle + DistributedSampler 逻辑。

### 4.3 原有逻辑不变 (L166-L177)

非 AFSS 模式（`batch_sampler=None`）走原有路径，行为完全不受影响。

---

## 5. 修改文件: `ultralytics/cfg/default.yaml`

**目的**: 添加 AFSS 相关配置参数，用户可通过命令行或 YAML 覆盖来控制 AFSS 行为。共 23 个参数（8 个基础 + 15 个 P0-P2 优化选项）。

### 5.1 基础参数 (L36-L44)

```yaml
# AFSS (Anti-Forgetting Sampling Strategy) - CVPR 2026
afss: False              # (bool) 是否启用 AFSS
afss_auto_tune: False    # (bool) 自动推荐 AFSS 参数（覆盖手动值）
afss_easy_thresh: 0.8    # (float) 充分性 ≥ 0.8 分类为 Easy（P0-2 动态提升的基准值）
afss_hard_thresh: 0.3    # (float) 充分性 < 0.3 分类为 Hard（P0-2 动态提升的基准值）
afss_easy_ratio: 0.02    # (float) Easy 图像每 epoch 采样比例 ~2%（P0-1 渐进提升的基准值）
afss_moderate_ratio: 0.4 # (float) Moderate 图像每 epoch 采样比例 ~40%（P0-1 渐进提升的基准值）
afss_update_interval: 5  # (int) 状态更新间隔（epoch）
afss_warmup_epochs: 10   # (int) AFSS 启用前的 warmup epoch 数
```

### 5.2 P0-P2 优化选项 (L45-L60)

```yaml
# AFSS optimization options (P0-P2)
afss_progressive_ratio: True       # (bool) P0-1 后期逐步提升 easy/moderate 比例，保障深度特征精修
afss_progressive_easy_max: 0.15    # (float) P0-1 easy_ratio 渐进上限
afss_progressive_mod_max: 0.70     # (float) P0-1 moderate_ratio 渐进上限

afss_dynamic_thresh: True          # (bool) P0-2 后期逐步提升阈值，让更多图留 Moderate 持续训练
afss_dynamic_thresh_max_easy: 0.92 # (float) P0-2 easy_thresh 渐进上限
afss_dynamic_thresh_max_hard: 0.50 # (float) P0-2 hard_thresh 渐进上限

afss_auto_fallback: True           # (bool) P0-6 验证集 mAP 下降时自动关闭 AFSS

afss_object_level: True            # (bool) P1-3 漏检小/罕见目标的图不判 Easy
afss_small_area_ratio: 0.02        # (float) P1-3 小目标面积阈值（占图像面积比例）

afss_class_aware: True             # (bool) P1-4 弱势类别图像强制选入
afss_weak_class_thresh: 0.7        # (float) P1-4 弱势类别充分性阈值

afss_multi_adapt: True             # (bool) P1-5 每 3 个评估周期重新 adapt_ratios

afss_bn_sync: False                # (bool) P2-7 评估前同步 BN 统计量（默认关闭，有额外开销）

afss_sample_eval: True             # (bool) P2-8 大数据集只评估 20% 子集
afss_eval_sample_ratio: 0.2        # (float) P2-8 采样评估比例
```

**位置**: `resume` 和 `amp` 之间  
**设计**: 所有 P0-P2 优化默认开启（除 `afss_bn_sync` 默认关闭因有额外开销），用户可按需独立关闭某项优化。

---

## 使用方法

### 方式一：自动推荐 + 全部优化（推荐）

```bash
# 根据数据集规模自动计算基础参数 + 启用所有 P0-P2 优化（默认开启）
yolo detect train model=yolov13n.pt data=coco128.yaml epochs=100 \
    afss=True afss_auto_tune=True
```

Python 脚本：
```python
model.train(
    data='cfg/datasets/my_data.yaml',
    epochs=3000, imgsz=640, batch=16, workers=12,
    afss=True,
    afss_auto_tune=True,          # 自动推荐基础参数
    # 以下 P0-P2 优化默认全部开启，无需显式设置
    # afss_progressive_ratio=True, # P0-1 渐进式比例
    # afss_dynamic_thresh=True,    # P0-2 动态阈值
    # afss_auto_fallback=True,     # P0-6 自动回退
    # afss_object_level=True,      # P1-3 对象级充分性
    # afss_class_aware=True,       # P1-4 类别感知
    # afss_multi_adapt=True,       # P1-5 多次自适应
    # afss_sample_eval=True,       # P2-8 采样评估
)
```

### 方式二：手动设置参数 + 选择性启用优化

```bash
yolo detect train model=yolov13n.pt data=coco128.yaml epochs=100 \
    afss=True \
    afss_easy_ratio=0.2 \
    afss_moderate_ratio=0.7 \
    afss_warmup_epochs=30 \
    afss_progressive_ratio=False \  # 关闭渐进式
    afss_class_aware=False          # 关闭类别感知
```

### 方式三：启用 BN 同步（P2-7，有额外开销）

```bash
yolo detect train model=yolov13n.pt data=coco128.yaml epochs=100 \
    afss=True afss_auto_tune=True \
    afss_bn_sync=True               # 启用 BN 统计量同步
```

### 不启用 AFSS（默认行为）

```bash
# 不传 afss 参数或 afss=False，训练流程完全不受影响
yolo detect train model=yolov13n.pt data=coco128.yaml epochs=100
```

### 日志输出示例

**自动推荐 + 全优化模式**:

```
============================================================
  AFSS Auto-Tune Recommendations
============================================================
  Dataset        : 1,013 images, 10 classes
  Batch size     : 16
  Epochs         : 3000
------------------------------------------------------------
  easy_thresh    : 0.8   (≥ this → Easy)
  hard_thresh    : 0.3   (< this → Hard)
  easy_ratio     : 21.6%  (sample rate for Easy images)
  moderate_ratio : 86.7%  (sample rate for Moderate images)
  update_interval: 5 epochs
  warmup_epochs  : 25 epochs
------------------------------------------------------------
  Est. active set     : ~345 / 1,013 (34%)
  Est. training speedup: ~2.9x per epoch
  Total AFSS updates : ~595 times during training
============================================================

AFSS enabled: 1013 images, easy_thresh=0.8, hard_thresh=0.3, easy_ratio=0.216,
  moderate_ratio=0.867, update every 5 epochs, warmup 25 epochs,
  progressive_ratio=True, dynamic_thresh=True, object_level=True,
  class_aware=True, multi_adapt=True

...（前 25 epoch 正常训练）

AFSS: Updating image states at epoch 25...
AFSS: Computing per-image metrics: 100%|██████████| 32/32 [00:08<00:00, 4.00it/s]
AFSS: Easy=243(24.0%) Moderate=466(46.0%) Hard=304(30.0%) MeanS=0.352
  [thresh E=0.80 H=0.30 ratio E=0.026 M=0.420 weak_cls=3]

AFSS: Adapted ratios (adapt #1) based on real distribution (Easy 243, Moderate 466, Hard 304)
  easy_ratio: 0.216 → 0.248
  moderate_ratio: 0.867 → 0.867
  active set: 468 / 1,013 (46%)

...（epoch 100，训练中期）
AFSS: Easy=620(61.2%) Moderate=280(27.6%) Hard=113(11.2%) MeanS=0.651
  [thresh E=0.85 H=0.38 ratio E=0.079 M=0.548 weak_cls=1]
  → P0-1: easy_ratio 已从 0.026 渐进升到 0.079
  → P0-2: easy_thresh 已从 0.80 渐进升到 0.85

...（epoch 200，训练后期）
AFSS: Easy=850(83.9%) Moderate=130(12.8%) Hard=33(3.3%) MeanS=0.812
  [thresh E=0.92 H=0.50 ratio E=0.137 M=0.680 weak_cls=0]
  → P0-1: easy_ratio 渐进到 0.137，Easy 图看得更多，保障深度特征
  → P0-2: easy_thresh 升到 0.92，更多图留 Moderate 持续训练

...（P0-6 触发回退时的警告日志，仅当性能下降时）
AFSS Health: val fitness 0.7421 below baseline 0.7856 (bad epochs: 1/3)
AFSS Health: val fitness 0.7388 below baseline 0.7856 (bad epochs: 2/3)
AFSS Health: val fitness 0.7302 below baseline 0.7856 (bad epochs: 3/3)
AFSS Health: Auto-disabling AFSS — validation performance degraded.
  Falling back to full-data training.
```

---

## 设计注意事项

### 基础设计

1. **向后兼容**: `afss=False`（默认）时，所有修改不影响原始训练流程
2. **InfiniteDataLoader 兼容**: `AFSSBatchSampler` 使用 `while True` 无限循环适配 `_RepeatSampler`
3. **NMSFree 兼容**: `compute_per_image_metrics()` 同时处理 `Detect_NMSFree`（DFL 原始输出需 `decode_bboxes` 解码）和标准 `Detect`（已解码输出直接 NMS）两种检测头
4. **DDP 兼容**: AFSS 仅在 `RANK in {-1, 0}` 时初始化，非主进程不受影响
5. **GPU 设备一致**: GT 框和类别通过 `.to(device)` 显式迁移到 GPU，避免 `box_iou` 设备不匹配
6. **内存效率**: 使用 numpy 数组存储 per-image 状态，万级图像仅占几十 KB
7. **评估缓存**: `_afss_eval_dataset` / `_afss_eval_loader` 首次创建后复用，避免每次更新重复扫描标签
8. **rect=False**: 评估数据集不使用矩形模式，避免同一 batch 内图像尺寸不一致导致 `torch.stack` 报错

### 安全机制

9. **自动推荐安全约束**: `suggest_afss_params()` 保证活跃集 ≥ 25%，`num_images < 500` 时自动禁用 AFSS
10. **自动推荐可覆盖**: `afss_auto_tune=True` 时仍可传入 `easy_thresh` 和 `hard_thresh` 作为参考值，其余参数由算法计算
11. **自适应调参**: `adapt_ratios()` 在 AFSS 更新后利用真实难度分布调整基准采样比例，确保活跃集 ≥ 25% 且 ≥ batch_size × 16

### P0-P2 优化设计

12. **P0-1 渐进式比例**: `easy_ratio` 和 `moderate_ratio` 随训练进度从基准值渐进升到上限(0.15/0.70)，解决后期 Easy 图欠采样导致的深度特征精修不足。基准值由 `adapt_ratios()` 修正，渐进值由 `_get_dynamic_easy_ratio()` / `_get_dynamic_moderate_ratio()` 实时计算
13. **P0-2 动态阈值**: `easy_thresh` 和 `hard_thresh` 随训练进度从基准值渐进升到上限(0.92/0.50)，让更多图在后期保持 Moderate 持续训练。由 `_get_dynamic_easy_thresh()` / `_get_dynamic_hard_thresh()` 实时计算，`classify_images()` 调用
14. **P0-6 自动回退**: `_check_afss_health()` 监控验证集 fitness，连续 3 次低于基线 98% → 自动关闭 AFSS（`afss_manager=None`）并恢复 `_original_train_loader` 全量训练，无需人工干预。基线取历史最高 fitness
15. **P1-3 对象级充分性**: `compute_per_image_metrics()` 追踪 `missed_small_flags` / `missed_rare_flags`，`classify_images()` 中即使图像整体 S≥easy_thresh，只要还有漏检的小目标或罕见类目标 → 降级为 Moderate，避免"假性 Easy"
16. **P1-4 类别感知**: `_compute_weak_classes()` 计算每个类别的平均充分性，弱势类别(S<`weak_class_thresh`)的图像在 `sample_indices()` 中强制选入活跃集，保障罕见类特征深度
17. **P1-5 多次自适应**: `adapt_ratios()` 通过 `_adapt_count % 3 == 0` 控制每 3 个评估周期重新调整基准比例，适应训练中后期的分布剧变（而非原论文的只调一次）
18. **P2-7 BN 统计量同步**: `afss_bn_sync=True` 时，`compute_per_image_metrics()` 在评估前先在全量数据上做前向更新 BN running stats，防止活跃集偏斜导致的 BN 漂移（默认关闭，有额外开销）
19. **P2-8 采样评估**: `afss_sample_eval=True` 且 `n_images > 2000` 时，`compute_per_image_metrics()` 只评估随机 20% 子集（`afss_eval_sample_ratio`），未评估的图像沿用上次分级，降低评估开销

### 返回格式变更

20. **dict 返回**: `compute_per_image_metrics()` 从原来的 `(indices, precisions, recalls)` tuple 改为返回 dict（含 7 个键），以支持 P1-3 对象级 flags 和 P1-4 类别列表的传递。`trainer.py` 中相应改为 `results["indices"]` 等键访问
