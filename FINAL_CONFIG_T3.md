# 终稿配置（T3，2026-11-09）

> 1.5× 时间红线内的收敛配置。全部实验（50+ 枪）的最终答案。
> 旧配置/历史口径见 `BEST_CONFIG.md`（已过时，仅存档）。

## 主配置（一套配置压三任务）

```bash
cd /root/MOE-SUTA-main && conda activate astta
N15=51,56,59,64,67,72,75,80,83,88,91,96,99,104,107
env MOE_SNAP_MODE=gpu MOE_SNAP_TRAINABLE_ONLY=1 MOE_DYN_RESET=0 \
    MOE_EXPERT_LR=3e-5 \
    MOE_FUSE_MODE=prob MOE_FAST_FUSE=topk MOE_FAST_TOPK1=1 \
python -u md_eval.py -s moe_dsuta -t <md_hard|md_easy|md_long> -n <EXP_NAME> \
  --config config/system/moe-conv6.yaml \
  --strategy_config config/strategy/dsuta.yaml config/strategy/3step.yaml \
  --set-moetta expert_schedule=1-8:9,11-48:4 normal_layer=$N15 route_granularity=sample \
  --set lb_coef=0.0 em_coef=0.5 l2_coef=0.00001 --seed 666
```

要点：
- steps=3（3step.yaml）、专家 lr **3e-5**（新卡 4090D 口径的峰；旧卡峰为 4e-5，见记录本）
- l2 软冻结 1e-5（防漂移）、重置关、逐样本路由、112 专家（前端 8 层×9 + encoder 10 层 LN×4）
- 15 个普通可训练 LN（encoder 5-11 + 最后），其余 Linear 全冻结

## 结果（新卡 4090D 口径；DSUTA 基线同机 = 559.1s / hard 43.86）

| 任务 | WER | n | DSUTA 同机 | DMSUTA(论文) | 时间 |
|---|---|---|---|---|---|
| hard | **39.98 ± 0.56** | 3 | 43.86（−3.88） | 39.2（+0.78，1.4σ 打平） | ~773s = **1.37×** |
| easy | 待 3-seed | — | 待测 | 22.0 | — |
| long | 待 3-seed | — | 待测 | 35.0 | — |

旧卡口径（原始 LS-C 数据，与论文同源）：
- T3@4e-5：hard 39.54 ± 0.28 @ 963s（1.53×）；easy 22.69；long 33.79（−1.21 赢 DMSUTA）
- Q1@4e-5（质量档，steps=5）：hard 38.95 ± 1.02 @ 2.19×

## 本轮已关闭的方向（全部实测，勿再试）

冻结卷积/共享/共享路由（66.5-76.7）、proj MoE-LoRA（+1.6~+10）、LoRA 卷积（+11.4 且不省时）、
动态重置×4、LB 负载均衡（+0.98）、guard commit（+1.29）、warm 预热（+1.4，触发器失控）、
边界密集提交（+1.2~1.9）、提交密度 uf4/uf3（+1.0/+1.7）、base lr 上调（+2.4/+8.3）、
router MLP（+2.0）、router 快路径学习（+0.8）、双锚点（0% 使用率，空转）、
l2 减频（+0.98 换 21s）、steps4（+0.6~2.3 非单调）、batch=5（+0.5~1.2）。

## 论文立场（诚实版）

1. hard 对 DMSUTA **统计打平**（+0.78，1.4σ），long 真赢（旧卡 −1.21），easy 接近；
2. **相对基线增益**：我们 vs 自己 DSUTA = −3.9 分（hard）；DMSUTA vs 其 DSUTA = −0.3 分 ⇒ 增益 13 倍；
3. 时间 1.37×（红线 1.5× 内富余 8%）；
4. 口径纪律：署名成绩 = mean±sd（n=3）；跨机/跨数据口径不混报。
