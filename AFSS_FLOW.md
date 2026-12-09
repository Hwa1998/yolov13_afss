# AFSS 防遗忘采样策略 — 完整流程说明

> **论文**: "Does YOLO Really Need to See Every Training Image in Every Epoch?" (CVPR 2026)
>
> **核心思想**: 传统训练每个 epoch 所有图像都参与；AFSS 让已学会的 Easy 图像少看，还没学会的 Hard 图像多看，从而加速训练且不损失精度。

---

## 0. 与原论文对比：新增与调整

下表对比了原论文设计与本项目实际实现的差异，标注了每项改动的动机。

| 维度 | 原论文 (CVPR 2026) | 本项目实现 | 改动动机 |
|------|-------------------|-----------|----------|
| **训练框架** | 独立训练循环 | 集成到 Ultralytics YOLOv13 框架 | 论文代码基于自定义训练器，需适配 Ultralytics 的 `InfiniteDataLoader`、`_RepeatSampler`、DDP 等机制 |
| **检测头兼容** | 仅标准 Detect | 同时支持 `Detect` 和 `Detect_NMSFree` | YOLOv13 新增 NMSFree 检测头，输出为 DFL 原始张量，需额外解码后才能做 IoU 匹配 |
| **GT 设备对齐** | 未涉及（假设数据在正确设备） | `preprocess_batch` 中显式 `.to(device)` 迁移 GT 框/类别 | Ultralytics 默认只迁移 img 到 GPU，bboxes/cls 留在 CPU，导致 `box_iou` 设备不匹配 |
| **采样比例** | 固定值：Hard 100%, Moderate 40%, Easy 2% | 支持手动设置 + 自动推荐 + warmup 后自适应 + **渐进式比例(P0-1)**，四者可叠加 | 论文在 COCO（118k 图像）上验证，直接套用到中小数据集会导致活跃集过小；后期固定比例导致深度特征精修不足 |
| **参数初始化** | 人工调参 | `suggest_afss_params()` 根据数据集规模自动计算初始值 | 不同规模数据集需要不同的采样策略，手工调参成本高 |
| **自适应调参** | 无（全程固定比例） | `adapt_ratios()` warmup 后基于真实分布修正比例，**支持多次自适应(P1-5)** | 论文假设 Easy/Moderate/Hard 分布约 70/20/10，但实际分布因任务而异；后期分布剧变时需重新调整 |
| **难度阈值** | 固定 easy_thresh=0.8, hard_thresh=0.3 | **动态阈值提升(P0-2)**：easy_thresh 从 0.8 渐进升到 0.92，hard_thresh 从 0.3 升到 0.50 | 后期固定阈值过于宽松，Easy 判定不够严格，深度特征学习不足 |
| **充分性评估** | 仅图像级 S_i = min(P_i, R_i) | **对象级充分性(P1-3)**：漏检小目标/罕见类目标的图像不判为 Easy | 图像整体 S≥0.8 但仍有 20% 关键漏检时，仍需持续训练 |
| **类别均衡** | 无类别感知 | **类别感知采样(P1-4)**：弱势类别(平均 S<0.7)的图像强制选入 | 罕见类/弱势类变 Easy 后欠训练，特征深度不足 |
| **活跃集保护** | 无显式约束 | 强制约束活跃集 ≥ 25% 且 ≥ batch_size × 16 | 防止采样比例过于激进导致训练信息严重丢失（实测 1013 张图活跃集仅 16%，精度下降） |
| **小数据集安全退出** | 无 | `num_images < 500` 自动禁用 AFSS | 极小数据集不适合采样加速，强行采样反而损害模型收敛 |
| **性能监控** | 无 | **自动回退机制(P0-6)**：验证集 fitness 连续 3 次低于基线 98% → 自动关闭 AFSS | AFSS 损害性能时无人工干预下的安全兜底 |
| **BN 统计量** | 未涉及 | **BN 统计量同步(P2-7)**：评估前在全量数据上更新 BN running stats | 后期活跃集偏斜导致 BN 统计量漂移，影响推理 |
| **评估开销** | 每次全量推理 | **采样评估(P2-8)**：大数据集(>2000张)只评估随机 20% 子集 | 大数据集全量评估开销大，统计抽样足够分级 |
| **评估缓存** | 每次更新重新扫描 | `_afss_eval_dataset` 首次创建后缓存复用 | Ultralytics 标签扫描较慢，避免每次更新重复扫描 |
| **矩形推理限制** | 未涉及 | 评估时强制 `rect=False` | Ultralytics 矩形模式下 batch 内图像尺寸不一致，导致 `torch.stack` 报错 |
| **配置方式** | 代码硬编码 | `default.yaml` 暴露 23 个配置项 + CLI 参数 | 便于用户通过 `yolo train afss=True` 一行命令启用，每个优化可独立开关 |
| **多进程兼容** | 未涉及 | `RANK in {-1, 0}` 初始化 + FlashAttention 回退 + worker 日志去重 | Ultralytics DDP 下多进程/多 worker 场景需额外处理 |

### 核心改进：三重自适应机制

原论文使用**固定参数**，本项目引入了**三重自适应**，三者完全解耦：

```
┌─────────────────────────────────────────────────────────────────┐
│  第一层：suggest_afss_params()（afss_auto_tune=True 时生效）      │
│  ─────────────────────────────────────────────────────────────  │
│  时机：训练开始前（_setup_train）                                   │
│  依据：数据集规模（N）+ batch size + epochs                       │
│  输出：warmup_epochs, easy_ratio, moderate_ratio, update_interval │
│  性质：基于经验的启发式公式，用假设分布 70/20/10 估算               │
└─────────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│  第二层：adapt_ratios()（所有 AFSS 场景均生效）                     │
│  ─────────────────────────────────────────────────────────────  │
│  时机：warmup 结束后首次 AFSS 更新，之后每 3 个评估周期重复(P1-5)  │
│  依据：compute_per_image_metrics() 产出的真实 Easy/Mod/Hard 分布   │
│  输出：修正后的 easy_ratio, moderate_ratio                        │
│  性质：基于真实观测值的精确修正                                    │
└─────────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│  第三层：渐进式 + 动态阈值（每个 epoch 自动生效）                    │
│  ─────────────────────────────────────────────────────────────  │
│  时机：每个 epoch 采样时                                          │
│  依据：训练进度 progress = (epoch - warmup) / (total - warmup)    │
│  输出：                                                           │
│    P0-1: easy_ratio 从 base 值渐进升到 0.15                       │
│          moderate_ratio 从 base 值渐进升到 0.70                   │
│    P0-2: easy_thresh 从 0.8 渐进升到 0.92                        │
│          hard_thresh 从 0.3 渐进升到 0.50                        │
│  性质：训练后期自动放宽采样、收紧阈值，保障深度特征精修              │
└─────────────────────────────────────────────────────────────────┘
```

**典型场景**：

| 用户配置 | 第一层 | 第二层 | 第三层 | 最终参数来源 |
|---------|--------|--------|--------|------------|
| `afss_auto_tune=True` | ✅ 基于数据规模计算 | ✅ 基于真实分布修正(多次) | ✅ 渐进式+动态阈值 | 自动推荐 + 真实修正 + 进度自适应 |
| `afss_auto_tune=False` | ✖️ 跳过 | ✅ 基于真实分布修正(多次) | ✅ 渐进式+动态阈值 | 手动/默认值 + 真实修正 + 进度自适应 |
| `afss=False` | ✖️ | ✖️ | ✖️ | 不启用 AFSS |

---

## 1. 核心指标：学习充分性

对每张训练图像 i，定义学习充分性：

```
S_i = min(Precision_i, Recall_i)
```

- **P 高 R 低** = 漏检多（该学的没学到）
- **P 低 R 高** = 误检多（学到了噪声）
- **P 和 R 都高** = 学会了（Easy 图像）

### P1-3：对象级充分性增强

单纯图像级 S_i 有盲区：一张图有 10 个目标，模型检出 9 个(S=0.9→Easy)，但漏检的 1 个可能是关键小目标。

本项目新增对象级检查：
- **漏检小目标**：GT 面积 < 图像面积 × 2% 的漏检目标 → `has_missed_small = True`
- **漏检罕见类目标**：出现频率 < 5% 图像的类别中的漏检目标 → `has_missed_rare = True`
- **降级规则**：即使 S_i ≥ easy_thresh，只要 `has_missed_small` 或 `has_missed_rare` 为 True → 降级为 Moderate

---

## 2. 三级图像分类

### P0-2：动态阈值

阈值不再是固定的 0.8/0.3，而是随训练进度渐进提升：

| 训练阶段 | easy_thresh | hard_thresh | 效果 |
|---------|-------------|-------------|------|
| 早期 (progress=0) | 0.80 | 0.30 | 标准 AFSS，加速明显 |
| 中期 (progress=0.5) | 0.86 | 0.40 | 更多图留 Moderate 持续训练 |
| 后期 (progress=1.0) | 0.92 | 0.50 | 严格 Easy 判定，保障深度特征 |

### P1-3 + P1-4：分级规则

| 级别 | 条件 | 每 epoch 采样比例 | 采样机制 |
|------|------|-------------------|----------|
| **Hard** | S_i < cur_hard_thresh | 100% 全量 | 全部参与 |
| **Moderate** | cur_hard_thresh ≤ S_i < cur_easy_thresh，**或** S_i ≥ cur_easy_thresh 但有漏检小/罕见目标(P1-3) | 渐进式 ~40%→70%(P0-1) | 强制覆盖（≥3 epoch 未参与）+ 随机补充 |
| **Easy** | S_i ≥ cur_easy_thresh 且无漏检小/罕见目标 | 渐进式 ~2%→15%(P0-1) | 强制复习（≥10 epoch 未参与）+ 随机多样性 |

### P1-4：弱势类别强制纳入

```
弱势类别 = 平均充分性 S_c < 0.7 的类别
→ 所有包含弱势类别的图像强制选入活跃集（即使该图整体 S_i 高）
```

---

## 3. 训练时间线

### 3.1 Warmup 阶段（Epoch 0 ~ warmup_epochs-1）

```
Epoch 0 ─────────── Warmup（全量训练）─────────────────── Epoch warmup-1
  │                    所有图像 100% 参与                       │
  │                    行为完全等同普通训练                       │
  │                    AFSS 不激活                               │
  ▼                                                            ▼
```

### 3.2 第一次 AFSS 更新（Epoch warmup 结束时）

```
Epoch warmup 训练完毕
  │
  ├─ 1. AFSSManager.should_update(warmup) == True
  │
  ├─ 2. compute_per_image_metrics()
  │     → P2-7: (可选) BN 统计量同步 — 全量数据前向更新 BN running stats
  │     → P2-8: (可选) 采样评估 — 大数据集只评估 20% 子集
  │     → P1-3: 追踪漏检小目标/罕见类目标的 flags
  │     → P1-4: 追踪每张图包含的类别列表
  │     → EMA 模型推理 → 贪心 IoU 匹配 → P_i, R_i
  │
  ├─ 3. AFSSManager.update_metrics()
  │     → 更新所有图像的 P, R, S_i
  │     → P1-3: 更新 has_missed_small / has_missed_rare
  │     → P1-4: 更新 image_classes + 计算 weak_classes
  │     → 分级 Easy / Moderate / Hard（使用动态阈值 P0-2）
  │
  ├─ 4. 日志输出
  │     AFSS: Easy=1200(24.0%) Moderate=2300(46.0%) Hard=1500(30.0%)
  │           MeanS=0.352 [thresh E=0.81 H=0.31 ratio E=0.026 M=0.420 weak_cls=3]
  │
  └─ 5. 自适应调参（首次 + 每 3 周期重复 P1-5）
        AFSSManager.adapt_ratios()
        → 基于真实分布调整 easy_ratio / moderate_ratio
        → 确保活跃集 ≥ 25%
```

### 3.3 AFSS 采样训练阶段（Epoch warmup+1 ~ 下次更新前）

```
每个 epoch 开始时：
  │
  ├─ AFSSManager.current_epoch = epoch
  │
  ├─ P0-6: _check_afss_health(epoch)
  │   → 监控验证集 fitness，连续 3 次低于基线 98% → 自动关闭 AFSS
  │
  ├─ AFSSBatchSampler._compute_active()
  │   → 检测到 epoch 变化
  │   → 调用 AFSSManager.sample_indices(epoch)
  │   → P0-1: 计算渐进式采样比例
  │   → P1-4: 强制纳入弱势类别图像
  │   → 三级采样（使用动态比例 P0-1 + 动态阈值 P0-2 + 对象级 P1-3）：
  │       Hard → 全量参与
  │       Moderate → 渐进式比例（强制覆盖 + 随机补充）
  │       Easy → 渐进式比例（强制复习 + 随机多样性）
  │   → 返回活跃索引列表
  │
  ├─ DataLoader 只加载这些图像
  │   → 每 epoch 的 batch 数减少 → 训练加速
  │
  └─ 训练正常进行（mosaic 增强 + 前向 + 反向）
```

### 3.4 后续 AFSS 更新（每 update_interval 个 epoch）

```
Epoch warmup+5  → 第二次更新 → Easy 更多 → 活跃集更小 → 训练更快
                  P1-5: 每 3 个评估周期重新 adapt_ratios
Epoch warmup+10 → 第三次更新 → ...
Epoch warmup+15 → 第四次更新 → P1-5: 重新 adapt_ratios（第 2 次）
...
直到训练结束（epoch 跑满 或 early stop）
```

随着训练推进：
- 模型越来越好 → Easy 图像越来越多 → 每 epoch 需训练的图像越来越少 → **训练越来越快**
- P0-1: easy_ratio 渐进提升 → 后期 Easy 图看得更多 → **深度特征有保障**
- P0-2: easy_thresh 渐进提升 → 更多图留 Moderate → **持续训练更充分**
- P0-6: 持续监控验证集 → **性能下降自动回退**

---

## 4. 采样细节示例

以 epoch warmup+1 为例，假设分级结果：

```
总分级：Hard=500, Moderate=300, Easy=213
P1-4: weak_classes={3, 7} → 含这些类的图像强制选入（假设 15 张）
```

### Hard 图像（500 张）

```
500 张 → 全部 500 张参与
└─ 更新 last_used_epoch = current_epoch
```

### P1-4：弱势类别图像（15 张）

```
15 张（来自 Easy + Moderate，含弱势类 3 或 7）
→ 全部强制选入，即使该图 S_i 高
→ 更新 last_used_epoch
```

### Moderate 图像（300 张，目标 300 × cur_moderate_ratio ≈ 120 张）

```
排除已选入的弱势类图像后：
├─ 强制覆盖：last_used_epoch 距今 ≥ 3 epoch 的
│   → 假设 80 张满足条件
│   → 80 张全部参与，更新 last_used_epoch
│
├─ 随机补充：从剩余中随机选 40 张
│   → 更新 last_used_epoch
│
└─ 共 120 张参与（不含已选入的弱势类图像）
```

### Easy 图像（213 张，目标 213 × cur_easy_ratio ≈ 6 张）

```
排除已选入的弱势类图像后：
├─ 强制复习（目标的一半≈3张）：last_used_epoch 距今 ≥ 10 epoch 的
│   → 假设 2 张满足条件（防遗忘）
│   → 全部参与
│
├─ 随机多样性（目标的另一半≈3张）：从剩余中随机选
│
└─ 共 5 张参与
```

### 汇总

```
总活跃集 = 500(Hard) + 15(弱势类) + 120(Moderate) + 5(Easy) = 640 张
```

---

## 5. 完整数据流向图

```
┌──────────────────────────────────────────────────────────────┐
│  训练开始 (epoch 0)                                            │
│                                                               │
│  train_loader ← AFSSBatchSampler (warmup 模式)                 │
│  → 所有图像全量参与，行为等同普通训练                              │
└────────────────────────┬─────────────────────────────────────┘
                         │ epoch 0~warmup-1 正常训练
                         ▼
┌──────────────────────────────────────────────────────────────┐
│  epoch warmup: should_update(warmup) == True                  │
│                                                               │
│  ① AFSSManager.current_epoch = warmup                         │
│  ② epoch warmup 训练完毕                                       │
│  ③ compute_per_image_metrics()                                │
│     → P2-7: (可选) BN 统计量同步                                │
│     → P2-8: (可选) 采样评估（大数据集 20% 子集）                  │
│     → P1-3: 追踪 missed_small / missed_rare                   │
│     → P1-4: 追踪 image_classes                                │
│     → EMA 模型 eval() → 推理 + IoU 匹配 → P_i, R_i             │
│  ④ AFSSManager.update_metrics(indices, P, R, epoch,           │
│         missed_small_flags, missed_rare_flags,                │
│         image_classes_list)                                   │
│     → sufficiency[i] = min(P_i, R_i)                          │
│     → P1-3: 更新对象级 flags                                   │
│     → P1-4: 更新类别信息 + 计算 weak_classes                    │
│     → P0-2: 使用动态阈值分级 Easy / Moderate / Hard             │
│  ⑤ 日志输出分布统计 + 动态阈值/比例/弱势类信息                    │
│  ⑥ P1-5: adapt_ratios()（首次 + 每 3 周期重复）                 │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────┐
│  epoch warmup+1 开始                                           │
│                                                               │
│  AFSSManager.current_epoch = warmup+1                         │
│  P0-6: _check_afss_health(epoch) → 监控验证集                  │
│  AFSSBatchSampler._compute_active()                           │
│    → 检测到 epoch 变化 → 调用 sample_indices(warmup+1)          │
│    → P0-1: 计算渐进式采样比例                                   │
│    → P1-4: 强制纳入弱势类别图像                                 │
│    → P0-2: 使用动态阈值分级                                     │
│    → P1-3: 有漏检小/罕见目标的图降级为 Moderate                  │
│    → 三级采样：Hard 全量 + Moderate 渐进比例 + Easy 渐进比例     │
│    → 返回活跃索引列表                                           │
│                                                               │
│  __iter__() 内 while True:                                    │
│    → shuffle 活跃索引                                          │
│    → 按 batch_size 切分 → yield 批次                            │
│                                                               │
│  效果：batch 数减少 → 训练加速                                  │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────┐
│  epoch warmup+5: should_update() == True                      │
│  → 重复步骤 ①~⑥                                               │
│  → P1-5: 若 adapt_count % 3 == 0 → 重新 adapt_ratios          │
│  → 此时模型更好了，Easy 图像变多                                 │
│  → P0-1: easy_ratio 渐进提升 → Easy 图看得更多                  │
│  → P0-2: easy_thresh 渐进提升 → 更多图留 Moderate               │
└──────────────────────────────────────────────────────────────┘
```

---

## 6. 各文件职责分工

| 文件 | 核心类/函数 | 职责 |
|------|-------------|------|
| `ultralytics/utils/afss.py` | `AFSSManager` | 状态管理：存储每图的 P/R/S_i，分级(P0-2+P1-3)，采样(P0-1+P1-4)，自适应(P1-5) |
| `ultralytics/utils/afss.py` | `AFSSBatchSampler` | DataLoader 适配：无限循环迭代，epoch 变化时更换采样集 |
| `ultralytics/utils/afss.py` | `suggest_afss_params` | 参数自动推荐: 根据数据集规模计算最优 AFSS 超参数 |
| `ultralytics/data/build.py` | `build_dataloader` | 支持传入自定义 `batch_sampler` 参数 |
| `ultralytics/engine/trainer.py` | `_setup_train` | 训练前初始化 AFSS Manager + 传递 P0-P2 优化参数 + 存储 original_loader |
| `ultralytics/engine/trainer.py` | `_do_train` | 训练循环：epoch 开始设 current_epoch，epoch 结束触发更新 + 自适应调参 + P0-6 健康检查 |
| `ultralytics/engine/trainer.py` | `_check_afss_health` | **P0-6**: 监控验证集 fitness，性能下降时自动关闭 AFSS 回退全量训练 |
| `ultralytics/models/yolo/detect/train.py` | `compute_per_image_metrics` | 推理评估：P1-3 对象级追踪 + P2-7 BN同步 + P2-8 采样评估，返回 dict |
| `ultralytics/cfg/default.yaml` | AFSS 配置块 | 23 个配置参数控制 AFSS 行为（含 8 个基础 + 15 个优化选项） |

---

## 7. 配置参数一览

### 基础参数（8个）

```yaml
# AFSS (Anti-Forgetting Sampling Strategy) - CVPR 2026
afss: False              # (bool) 是否启用 AFSS
afss_auto_tune: False    # (bool) 自动推荐参数（覆盖手动值）
afss_easy_thresh: 0.8    # (float) 充分性 ≥ 0.8 分类为 Easy（P0-2 动态提升的基准值）
afss_hard_thresh: 0.3    # (float) 充分性 < 0.3 分类为 Hard（P0-2 动态提升的基准值）
afss_easy_ratio: 0.02    # (float) Easy 图像每 epoch 采样比例 ~2%（P0-1 渐进提升的基准值）
afss_moderate_ratio: 0.4 # (float) Moderate 图像每 epoch 采样比例 ~40%（P0-1 渐进提升的基准值）
afss_update_interval: 5  # (int) 状态更新间隔（epoch）
afss_warmup_epochs: 10   # (int) AFSS 启用前的 warmup epoch 数
```

### P0-P2 优化选项（15个）

```yaml
# AFSS optimization options (P0-P2)
# P0-1: 渐进式采样比例
afss_progressive_ratio: True       # (bool) 后期逐步提升 easy/moderate 比例，保障深度特征精修
afss_progressive_easy_max: 0.15    # (float) easy_ratio 渐进上限
afss_progressive_mod_max: 0.70     # (float) moderate_ratio 渐进上限

# P0-2: 动态阈值提升
afss_dynamic_thresh: True          # (bool) 后期逐步提升阈值，让更多图留 Moderate 持续训练
afss_dynamic_thresh_max_easy: 0.92 # (float) easy_thresh 渐进上限
afss_dynamic_thresh_max_hard: 0.50 # (float) hard_thresh 渐进上限

# P0-6: 自动回退机制
afss_auto_fallback: True           # (bool) 验证集 mAP 下降时自动关闭 AFSS

# P1-3: 对象级充分性
afss_object_level: True            # (bool) 漏检小/罕见目标的图不判 Easy
afss_small_area_ratio: 0.02        # (float) 小目标面积阈值（占图像面积比例）

# P1-4: 类别感知采样
afss_class_aware: True             # (bool) 弱势类别图像强制选入
afss_weak_class_thresh: 0.7        # (float) 弱势类别充分性阈值

# P1-5: 多次自适应
afss_multi_adapt: True             # (bool) 每 3 个评估周期重新 adapt_ratios

# P2-7: BN 统计量同步
afss_bn_sync: False                # (bool) 评估前同步 BN 统计量（默认关闭，有额外开销）

# P2-8: 采样评估
afss_sample_eval: True             # (bool) 大数据集只评估 20% 子集
afss_eval_sample_ratio: 0.2        # (float) 采样评估比例
```

### `afss_auto_tune=True` 时各参数如何计算

| 参数 | 计算公式 | 设计思路 |
|------|---------|--------|
| `warmup_epochs` | `max(10, min(50, N/40))` | 小数据集需更长 warmup 建立稳定模型 |
| `easy_ratio` | `0.02 × √(118k/N)`，上限 0.50 | 参照 COCO 基准，数据越少→采样越保守 |
| `moderate_ratio` | `0.40 × √(√(118k/N))`，上限 0.90 | 中等难度图像也需保守采样 |
| `update_interval` | `max(3, min(20, N/200))` | 平衡评估开销与更新频率 |

**强制约束**:
- 活跃集占比 ≥ 25%，不够则自动提升采样比例
- 活跃集张数 ≥ `batch_size × 16`
- `num_images < 500` 时自动禁用 AFSS

### 不同数据集规模推荐示例

| 数据集规模 | easy_ratio | moderate_ratio | warmup | 活跃集占比 | 预估加速 |
|----------|-----------|---------------|--------|----------|--------|
| 1,000 张 | ~22% | ~87% | 25 | ~34% | ~2.9x |
| 5,000 张 | ~10% | ~70% | 50 | ~29% | ~3.4x |
| 20,000 张 | ~5% | ~55% | 50 | ~25% | ~4.0x |
| 118,000 张 (COCO) | ~2% | ~40% | 50 | ~16% | ~6.3x |

---

## 8. 使用方法

### 方式一：自动推荐 + 全部优化（推荐）

```bash
# 根据数据集规模自动计算参数 + 启用所有 P0-P2 优化
yolo detect train model=yolov13n.pt data=coco128.yaml epochs=100 \
    afss=True afss_auto_tune=True
```

Python 脚本：
```python
model.train(
    data='cfg/datasets/my_data.yaml',
    epochs=3000, imgsz=640, batch=16, workers=12,
    afss=True,
    afss_auto_tune=True,          # 自动推荐参数
    # 以下优化默认全部开启，无需显式设置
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

### 不启用（默认行为，完全兼容）

```bash
yolo detect train model=yolov13n.pt data=coco128.yaml epochs=100
```

### 训练日志示例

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
```

---

## 9. 设计要点

### 基础设计

1. **向后兼容**: `afss=False`（默认）时训练流程完全不受影响
2. **InfiniteDataLoader 兼容**: `AFSSBatchSampler.__iter__()` 使用 `while True` 无限循环，适配 Ultralytics `_RepeatSampler` 只调用一次 `iter()` 的机制
3. **检测头兼容**: `compute_per_image_metrics()` 同时处理 `Detect_NMSFree`（DFL 原始输出需 `decode_bboxes` 解码）和标准 `Detect`（已解码输出直接 NMS）
4. **GPU 设备一致**: GT 框和类别通过 `.to(device)` 显式迁移到 GPU，避免 `box_iou` 设备不匹配
5. **DDP 兼容**: AFSS 仅在 `RANK in {-1, 0}` 时初始化
6. **评估缓存**: `_afss_eval_dataset` 首次创建后缓存复用，避免每次更新重复扫描标签
7. **rect=False**: 评估数据集不使用矩形模式，避免同一 batch 内图像尺寸不一致导致 `torch.stack` 报错

### 安全机制

8. **自动推荐安全约束**: `suggest_afss_params()` 保证活跃集 ≥ 25%，`num_images < 500` 时自动禁用 AFSS 并警告
9. **自动推荐可覆盖**: `afss_auto_tune=True` 时仍可传入 `easy_thresh` 和 `hard_thresh` 作为参考值，其余参数由算法计算
10. **自适应调参**: `adapt_ratios()` 在 AFSS 更新后利用真实难度分布调整 `easy_ratio` / `moderate_ratio`，确保活跃集 ≥ 25% 且 ≥ batch_size × 16

### P0-P2 优化设计

11. **P0-1 渐进式比例**: easy_ratio 和 moderate_ratio 随训练进度从基准值渐进升到上限(0.15/0.70)，解决后期 Easy 图欠采样导致的深度特征精修不足
12. **P0-2 动态阈值**: easy_thresh 和 hard_thresh 随训练进度从基准值渐进升到上限(0.92/0.50)，让更多图在后期保持 Moderate 持续训练
13. **P0-6 自动回退**: 监控验证集 fitness，连续 3 次低于基线 98% → 自动关闭 AFSS 回退全量训练，无需人工干预
14. **P1-3 对象级充分性**: 即使图像整体 S≥easy_thresh，只要还有漏检的小目标或罕见类目标 → 降级为 Moderate，避免"假性 Easy"
15. **P1-4 类别感知**: 计算每个类别的平均充分性，弱势类别(S<0.7)的图像强制选入活跃集，保障罕见类特征深度
16. **P1-5 多次自适应**: adapt_ratios 不再只执行一次，而是每 3 个评估周期重新调整，适应训练中后期的分布变化
17. **P2-7 BN 统计量同步**: (可选)评估前在全量数据上更新 BN running stats，防止活跃集偏斜导致的 BN 漂移
18. **P2-8 采样评估**: 大数据集(>2000张)只评估随机 20% 子集，未评估的图像沿用上次分级，降低评估开销
