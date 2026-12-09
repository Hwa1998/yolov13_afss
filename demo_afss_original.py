"""
AFSS 原始论文版本完整流程演示
论文: "Does YOLO Really Need to See Every Training Image in Every Epoch?" (CVPR 2026)

本脚本用具体数字模拟原论文的固定参数逻辑(无 auto-tune, 无 adapt_ratios),
完整展示 Warmup → 评估 → 分级 → 三级采样 → batch 切分 → 周期更新的全过程。
"""
import random
import numpy as np

# ===== 原始论文固定参数 =====
NUM_IMAGES = 1000
BATCH_SIZE = 16
WARMUP_EPOCHS = 10
UPDATE_INTERVAL = 5
EASY_THRESH = 0.8
HARD_THRESH = 0.3
EASY_RATIO = 0.02
MODERATE_RATIO = 0.4
EASY_REVIEW_INTERVAL = 10
MODERATE_REVIEW_INTERVAL = 3


class AFSSManagerOriginal:
    """原论文版本的 AFSSManager(固定参数,无自适应)。"""

    def __init__(self, num_images):
        self.num_images = num_images
        self.sufficiency = np.zeros(num_images, dtype=np.float32)
        self.last_used_epoch = np.full(num_images, -1, dtype=np.int32)
        self.current_epoch = 0
        self._easy = self._mod = self._hard = []
        self._dirty = True

    def update_metrics(self, sufficiency):
        self.sufficiency = sufficiency.copy()
        self._dirty = True

    def classify(self):
        if not self._dirty:
            return self._easy, self._mod, self._hard
        self._easy = [i for i in range(self.num_images) if self.sufficiency[i] >= EASY_THRESH]
        self._hard = [i for i in range(self.num_images) if self.sufficiency[i] < HARD_THRESH]
        self._mod = [i for i in range(self.num_images)
                     if HARD_THRESH <= self.sufficiency[i] < EASY_THRESH]
        self._dirty = False
        return self._easy, self._mod, self._hard

    def sample(self, epoch):
        """三级采样,返回活跃集索引列表。"""
        self.current_epoch = epoch
        if epoch < WARMUP_EPOCHS:
            self.last_used_epoch[:] = epoch
            return list(range(self.num_images))

        easy, moderate, hard = self.classify()
        selected = []

        # --- Hard: 100% 全量 ---
        selected.extend(hard)
        for idx in hard:
            self.last_used_epoch[idx] = epoch

        # --- Moderate: ~40% (强制覆盖 + 随机补充) ---
        if moderate:
            n_target = max(1, int(len(moderate) * MODERATE_RATIO))
            forced = [idx for idx in moderate
                      if (epoch - self.last_used_epoch[idx]) >= MODERATE_REVIEW_INTERVAL]
            if len(forced) > n_target:
                forced = random.sample(forced, n_target)
            selected.extend(forced)
            for idx in forced:
                self.last_used_epoch[idx] = epoch
            remaining = [idx for idx in moderate if idx not in set(forced)]
            n_rand = max(0, n_target - len(forced))
            if remaining and n_rand > 0:
                n_rand = min(n_rand, len(remaining))
                fill = random.sample(remaining, n_rand)
                selected.extend(fill)
                for idx in fill:
                    self.last_used_epoch[idx] = epoch

        # --- Easy: ~2% (强制复习 + 随机多样性,各占一半) ---
        if easy:
            n_target = max(1, int(len(easy) * EASY_RATIO))
            n_forced = max(1, n_target // 2)
            n_rand = max(1, n_target - n_forced)
            forced = [idx for idx in easy
                      if (epoch - self.last_used_epoch[idx]) >= EASY_REVIEW_INTERVAL]
            if len(forced) > n_forced:
                forced = random.sample(forced, n_forced)
            selected.extend(forced)
            for idx in forced:
                self.last_used_epoch[idx] = epoch
            remaining = [idx for idx in easy if idx not in set(forced)]
            if remaining and n_rand > 0:
                n_rand = min(n_rand, len(remaining))
                fill = random.sample(remaining, n_rand)
                selected.extend(fill)
                for idx in fill:
                    self.last_used_epoch[idx] = epoch

        return selected

    def should_update(self, epoch):
        if epoch < WARMUP_EPOCHS:
            return False
        return (epoch - WARMUP_EPOCHS) % UPDATE_INTERVAL == 0

    def stats(self):
        e, m, h = self.classify()
        return {
            "easy": len(e), "moderate": len(m), "hard": len(h),
            "easy_pct": 100.0 * len(e) / self.num_images,
            "mod_pct": 100.0 * len(m) / self.num_images,
            "hard_pct": 100.0 * len(h) / self.num_images,
            "mean_s": float(self.sufficiency.mean()),
        }


def fake_eval(epoch):
    """模拟一轮推理评估,生成每张图的 S_i(随训练推进整体提升)。"""
    base = 0.12 + 0.035 * epoch
    s = np.clip(np.random.normal(base, 0.22, NUM_IMAGES), 0, 1).astype(np.float32)
    return s


def main():
    random.seed(42)
    np.random.seed(42)
    mgr = AFSSManagerOriginal(NUM_IMAGES)

    print("=" * 72)
    print("   AFSS 原始论文版本 — 完整流程演示")
    print("   Does YOLO Really Need to See Every Training Image in Every Epoch?")
    print("=" * 72)
    print(f"\n【初始配置(原论文固定参数,无自适应)】")
    print(f"  数据集: {NUM_IMAGES} 张图    batch_size: {BATCH_SIZE}")
    print(f"  warmup: {WARMUP_EPOCHS} epoch    update_interval: {UPDATE_INTERVAL} epoch")
    print(f"  Easy阈值: S>={EASY_THRESH}    Hard阈值: S<{HARD_THRESH}")
    print(f"  Easy采样: {EASY_RATIO}    Moderate采样: {MODERATE_RATIO}")
    print(f"  Easy复习间隔: {EASY_REVIEW_INTERVAL} epoch   Moderate覆盖间隔: {MODERATE_REVIEW_INTERVAL} epoch")

    # ==================== 阶段 1: Warmup ====================
    print(f"\n{'='*72}")
    print(f"  阶段 1: Warmup  (Epoch 0 ~ {WARMUP_EPOCHS-1})")
    print(f"{'='*72}")
    print(f"\n  行为: 所有 {NUM_IMAGES} 张图 100% 参与,等同普通训练")
    nb_full = (NUM_IMAGES + BATCH_SIZE - 1) // BATCH_SIZE
    for ep in range(WARMUP_EPOCHS):
        active = mgr.sample(ep)
        if ep <= 2 or ep == WARMUP_EPOCHS - 1:
            print(f"  Epoch {ep:2d}: 活跃集={len(active)}/{NUM_IMAGES} (100%), "
                  f"batch数={nb_full}, last_used_epoch[全部]={ep}")
        elif ep == 3:
            print(f"  ... (Epoch 3~{WARMUP_EPOCHS-2} 同上)")

    # 展示 warmup 期间的 batch 构成
    print(f"\n  【Warmup batch 构成示例】(Epoch 0,尚未分级)")
    tmp = list(range(NUM_IMAGES))
    random.shuffle(tmp)
    for b in range(3):
        print(f"  Batch {b}: {tmp[b*BATCH_SIZE:(b+1)*BATCH_SIZE]}")
    print(f"  ... 共 {nb_full} 个 batch,纯随机打乱,无难度区分")

    # ==================== 阶段 2: 第一次评估 ====================
    print(f"\n{'='*72}")
    print(f"  阶段 2: 第一次 AFSS 评估  (Epoch {WARMUP_EPOCHS} 结束时)")
    print(f"{'='*72}")
    print(f"\n  should_update({WARMUP_EPOCHS}) = True → 触发评估")
    print(f"  compute_per_image_metrics() 执行流程:")
    print(f"    1. EMA 模型切换 eval 模式")
    print(f"    2. 构建无增强训练集(rect=False)")
    print(f"    3. 对 {NUM_IMAGES} 张图推理(conf=0.25, IoU=0.5)")
    print(f"    4. 贪心 IoU 匹配 → 统计每图 TP/FP/FN")
    print(f"    5. P_i = TP/(TP+FP), R_i = TP/(TP+FN)")
    print(f"    6. S_i = min(P_i, R_i)")

    s = fake_eval(WARMUP_EPOCHS)
    mgr.update_metrics(s)
    st = mgr.stats()
    easy, mod, hard = mgr.classify()

    print(f"\n  【评估结果】")
    print(f"  {'索引':>6}  {'S=min(P,R)':>10}  {'级别':>8}")
    print(f"  {'-'*32}")
    for idx in sorted(easy)[:2]:
        print(f"  {idx:6d}  {mgr.sufficiency[idx]:10.3f}  {'Easy':>8}")
    for idx in sorted(mod)[:2]:
        print(f"  {idx:6d}  {mgr.sufficiency[idx]:10.3f}  {'Moderate':>8}")
    for idx in sorted(hard)[:2]:
        print(f"  {idx:6d}  {mgr.sufficiency[idx]:10.3f}  {'Hard':>8}")

    print(f"\n  【分级统计】  MeanS = {st['mean_s']:.3f}")
    print(f"    Easy     = {st['easy']:4d} ({st['easy_pct']:5.1f}%)  [S >= {EASY_THRESH}]")
    print(f"    Moderate = {st['moderate']:4d} ({st['mod_pct']:5.1f}%)  [{HARD_THRESH} <= S < {EASY_THRESH}]")
    print(f"    Hard     = {st['hard']:4d} ({st['hard_pct']:5.1f}%)  [S < {HARD_THRESH}]")

    n_hard = st['hard']
    n_mod = st['moderate']
    n_easy = st['easy']
    n_mod_target = max(1, int(n_mod * MODERATE_RATIO))
    n_easy_target = max(1, int(n_easy * EASY_RATIO))
    est_active = n_hard + n_mod_target + n_easy_target
    print(f"\n  【预估活跃集】")
    print(f"    Hard全选({n_hard}) + Moderate {MODERATE_RATIO}×{n_mod}={n_mod_target} + Easy {EASY_RATIO}×{n_easy}={n_easy_target}")
    print(f"    = {est_active} / {NUM_IMAGES} = {100*est_active/NUM_IMAGES:.1f}%")
    print(f"    预估加速 ~{NUM_IMAGES/est_active:.2f}x")

    # ==================== 阶段 3: AFSS 采样训练 ====================
    print(f"\n{'='*72}")
    print(f"  阶段 3: AFSS 采样训练  (Epoch {WARMUP_EPOCHS+1} 开始)")
    print(f"{'='*72}")

    for ep in range(WARMUP_EPOCHS + 1, WARMUP_EPOCHS + 6):
        # 采样前记录 last_used_epoch 状态
        pre_lue = mgr.last_used_epoch.copy()
        active = mgr.sample(ep)
        active_set = set(active)
        nb = (len(active) + BATCH_SIZE - 1) // BATCH_SIZE

        # 统计活跃集中各级别的数量
        a_hard = len([i for i in active if i in set(hard)])
        a_mod = len([i for i in active if i in set(mod)])
        a_easy = len([i for i in active if i in set(easy)])

        # Moderate 强制覆盖统计(采样前)
        mod_forced = len([idx for idx in mod
                          if (ep - pre_lue[idx]) >= MODERATE_REVIEW_INTERVAL])
        mod_rand = a_mod - min(mod_forced, n_mod_target)

        # Easy 强制复习统计(采样前)
        easy_forced = len([idx for idx in easy
                           if (ep - pre_lue[idx]) >= EASY_REVIEW_INTERVAL])
        easy_forced_selected = min(easy_forced, max(1, n_easy_target // 2))
        easy_rand_selected = a_easy - easy_forced_selected

        print(f"\n  ┌─ Epoch {ep} ────────────────────────────────────────────")
        print(f"  │")
        print(f"  │  sample_indices({ep}) → 三级采样:")
        print(f"  │")
        print(f"  │  [Hard]   {n_hard}张 → 全选 {a_hard} 张 (100%)")
        print(f"  │           last_used_epoch[{a_hard}张] → {ep}")
        print(f"  │")
        print(f"  │  [Moderate] {n_mod}张 → 目标 {n_mod_target}张 (~{MODERATE_RATIO*100:.0f}%)")
        print(f"  │    强制覆盖: last_used_epoch <= {ep-MODERATE_REVIEW_INTERVAL} 的有 {mod_forced} 张 → 优先选入")
        print(f"  │    随机补充: 从剩余中随机选 → 共选 {a_mod} 张")
        print(f"  │    last_used_epoch[{a_mod}张] → {ep}")
        print(f"  │")
        print(f"  │  [Easy]   {n_easy}张 → 目标 {n_easy_target}张 (~{EASY_RATIO*100:.0f}%)")
        print(f"  │    强制复习: last_used_epoch <= {ep-EASY_REVIEW_INTERVAL} 的有 {easy_forced} 张 → 选 {easy_forced_selected} 张")
        print(f"  │    随机多样性: 从剩余随机选 {easy_rand_selected} 张")
        print(f"  │    last_used_epoch[{a_easy}张] → {ep}")
        print(f"  │")
        print(f"  │  活跃集 = {a_hard}(H) + {a_mod}(M) + {a_easy}(E) = {len(active)} 张")
        print(f"  │  占比 = {len(active)}/{NUM_IMAGES} = {100*len(active)/NUM_IMAGES:.1f}%")
        print(f"  │  batch数 = {nb}  (原来 {nb_full}),  加速 ~{NUM_IMAGES/len(active):.2f}x")
        print(f"  └{'─'*58}")

        # 第一个 AFSS epoch 展示 batch 构成
        if ep == WARMUP_EPOCHS + 1:
            print(f"\n  【Batch 构成示例 — Epoch {ep}】")
            print(f"  活跃集 {len(active)} 张 → random.shuffle → 按 batch_size={BATCH_SIZE} 顺序切分:")
            shuffled = list(active)
            random.shuffle(shuffled)
            for b in range(min(5, nb)):
                batch = shuffled[b*BATCH_SIZE:(b+1)*BATCH_SIZE]
                bh = len([i for i in batch if i in set(hard)])
                bm = len([i for i in batch if i in set(mod)])
                be = len([i for i in batch if i in set(easy)])
                print(f"  Batch {b}: H={bh} M={bm} E={be}  索引={batch}")
            print(f"  ... 共 {nb} 个 batch")
            print(f"  → 每个 batch 都是 Hard/Moderate/Easy 的【随机混合】")
            print(f"  → batch 内【不做】难度调整,梯度更新与普通训练完全相同")

        # 检查 epoch 结束时是否触发更新
        if mgr.should_update(ep + 1):
            print(f"\n  ★ Epoch {ep+1} 结束 → should_update({ep+1}) = True → 第二次评估")
            s = fake_eval(ep + 1)
            old_st = mgr.stats()
            mgr.update_metrics(s)
            new_st = mgr.stats()
            easy, mod, hard = mgr.classify()
            n_hard = new_st['hard']
            n_mod = new_st['moderate']
            n_easy = new_st['easy']
            n_mod_target = max(1, int(n_mod * MODERATE_RATIO))
            n_easy_target = max(1, int(n_easy * EASY_RATIO))

            print(f"\n  【第二次评估结果】(模型变好了)")
            print(f"    MeanS : {old_st['mean_s']:.3f} → {new_st['mean_s']:.3f}")
            print(f"    Easy  : {old_st['easy']:4d} ({old_st['easy_pct']:5.1f}%) → {new_st['easy']:4d} ({new_st['easy_pct']:5.1f}%)  {'↑' if new_st['easy']>old_st['easy'] else '↓'}")
            print(f"    Mod   : {old_st['moderate']:4d} ({old_st['mod_pct']:5.1f}%) → {new_st['moderate']:4d} ({new_st['mod_pct']:5.1f}%)")
            print(f"    Hard  : {old_st['hard']:4d} ({old_st['hard_pct']:5.1f}%) → {new_st['hard']:4d} ({new_st['hard_pct']:5.1f}%)  {'↓' if new_st['hard']<old_st['hard'] else '↑'}")
            print(f"    → Easy增多 → 活跃集将更小 → 训练更快!")

    # ==================== 阶段 4: 后续趋势 ====================
    print(f"\n{'='*72}")
    print(f"  阶段 4: 后续训练趋势  (Epoch {WARMUP_EPOCHS+6} ~ 35)")
    print(f"{'='*72}")
    print(f"\n  每 {UPDATE_INTERVAL} epoch 重新评估分级, 每 1 epoch 重新采样")
    print(f"\n  {'Epoch':>6} {'Easy':>6} {'Mod':>6} {'Hard':>6} | {'活跃集':>6} {'占比':>6} {'batch':>6} {'加速':>6}")
    print(f"  {'-'*52}")

    for ep in range(WARMUP_EPOCHS + 6, 36):
        if mgr.should_update(ep):
            s = fake_eval(ep)
            mgr.update_metrics(s)
            easy, mod, hard = mgr.classify()
        active = mgr.sample(ep)
        nb = (len(active) + BATCH_SIZE - 1) // BATCH_SIZE
        st = mgr.stats()
        if ep % 2 == 0 or ep == 35:
            print(f"  {ep:6d} {st['easy']:6d} {st['moderate']:6d} {st['hard']:6d} | "
                  f"{len(active):6d} {100*len(active)/NUM_IMAGES:5.1f}% {nb:6d} {NUM_IMAGES/len(active):5.2f}x")

    # ==================== 总结 ====================
    print(f"\n{'='*72}")
    print(f"  完整流程总结")
    print(f"{'='*72}")
    print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │ 时间线                                                        │
  ├──────────────────────────────────────────────────────────────┤
  │ Epoch 0~9    Warmup: 全量训练,所有图 100% 参与                │
  │ Epoch 10     ★第1次评估: 推理→P/R/S→分级 Easy/Mod/Hard       │
  │ Epoch 11~14  AFSS采样: 每epoch三级采样→活跃集→shuffle→batch  │
  │ Epoch 15     ★第2次评估: 重新算P/R/S→重新分级(模型变好)      │
  │ Epoch 16~19  AFSS采样: 用新分级继续采样,活跃集更小            │
  │ Epoch 20     ★第3次评估: ...                                 │
  │ ...          每5epoch评估,每1epoch采样,训练越来越快           │
  └──────────────────────────────────────────────────────────────┘

  两个时间尺度:
    • 评估周期(每5epoch): 重新计算P/R/S,更新难度分级
    • 采样周期(每1epoch): 基于当前分级+last_used_epoch重新采样

  采样→batch的关键:
    1. 图像级采样决定"这个epoch看哪些图"(活跃集)
    2. 活跃集 random.shuffle 后按 batch_size 顺序切分
    3. batch内 Hard/Moderate/Easy 随机混合,不按难度分批
    4. 梯度更新与普通训练完全相同,AFSS只控制"看哪些图"

  防遗忘机制:
    • Moderate: last_used_epoch距今>=3epoch → 强制选入(短期覆盖)
    • Easy:     last_used_epoch距今>=10epoch → 强制选入(长期复习)
""")


if __name__ == "__main__":
    main()
