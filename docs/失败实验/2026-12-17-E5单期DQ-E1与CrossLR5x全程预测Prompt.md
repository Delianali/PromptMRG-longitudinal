# 2026-12-17 · E5 从第一轮开始使用预测 Prompt

**6 轮结果。** 从第一轮起全程使用预测 Prompt，测试集 CE-F1 从 0.5211 降至 **0.4225**，召回率下降 15.49 个百分点。BLEU-4 从 0.1146 升至 0.1167，文本重合度与疾病召回率的变化方向相反。

## 1. 动机

全程使用标注 Prompt 时，Decoder 很少遇到“参考报告有积液，Prompt 却为 `[BLA]`”的情况。之前的 [Pred Prompt EP2](../../results/promptmrg_rad_dino_pred_prompt_ep2_2026-12-15/longitudinal.log) 在第一轮使用标注，第二轮一次性切换到预测，验证集 CE-F1 从 0.4235 降至 0.3572。E5 从第一轮就使用预测，避免中途切换。EP2 没有使用 DQ-E1，仅作背景参考。

## 2. 实验设计

沿用 **RAD-DINO + 单期 DQ-E1 + Decoder Cross-Attention 5 倍学习率**。两组使用相同的初始化配置，独立训练 6 轮，只改变训练时 18 个疾病 Prompt 的来源。

| 实验 | 第 1–6 轮训练 | 验证和测试 |
| --- | --- | --- |
| [已有对照](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_2026-12-15/longitudinal.log) | 100% 标注 Prompt | 预测 Prompt |
| E5 | 100% 预测 Prompt | 预测 Prompt |

每个病种取当前分类器在类别先验调整前的 `argmax`，替换 `[DEC]` 后的 18 个位置。真实标签继续监督分类，正文仍用真实报告训练。生成损失不通过离散选择回传到分类头，沿用 $\mathcal L=\mathcal L_{\mathrm{LM}}+4\mathcal L_{\mathrm{cls}}$。[训练实现](../../models/blip.py#L396)

- 使用原始纵向划分的全部 92,374 / 737 / 2,058 个样本。单期模型读取当前片和 CLIP 检索特征，不接入历史图文、K/V 增量或 E4 进展监督。
- 沿用对照的 `base_probs.json`、CLIP Top-21、batch size 18、随机种子 456789 和 Beam 3。预热 2,000 步，基础峰值学习率 $5\times10^{-5}$，仅 Decoder Cross-Attention 峰值为 $2.5\times10^{-4}$。

## 3. 实验结果

按验证集报告 CE-F1 选模。从 BLEU-1 到 CE-F1 各列均为选中权重在 2,058 例测试集上的结果。差值按原始精度计算。

| 模型 | 选中轮次 | Val CE-F1 | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CE-P | CE-R | CE-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 标注 Prompt 5× | 5 | 0.5059 | 0.4002 | 0.1146 | 0.1626 | 0.2766 | 0.5360 | 0.5678 | 0.5211 |
| E5 | 6 | 0.3968 | 0.4009 | 0.1167 | 0.1578 | 0.2748 | 0.5031 | 0.4129 | 0.4225 |

### 逐轮结果

加粗轮次为验证集选中的权重。

| 模型 | 轮次 | Train Loss | Val CE-F1 | Test CE-F1 | Test BLEU-4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E5 | 1 | 5.6635 | 0.3731 | 0.3502 | 0.1006 |
| E5 | 2 | 4.9359 | 0.3851 | 0.3759 | 0.1111 |
| E5 | 3 | 4.8051 | 0.3809 | 0.3919 | 0.1162 |
| E5 | 4 | 4.7064 | 0.3922 | 0.3956 | 0.1163 |
| E5 | 5 | 4.6278 | 0.3836 | 0.3915 | 0.1184 |
| E5 | **6** | 4.5844 | 0.3968 | 0.4225 | 0.1167 |

### 现象与可能原因

第 6 轮 E5 的测试集 CE-F1 回升至 0.4225，仍低于标注对照第 1 轮的 0.4391。两组各自选模后，测试集精确率相差 3.29 个百分点，召回率相差 15.49 个百分点，主要差距来自召回。

训练早期，预测标签与参考正文可能冲突。例如 Prompt 表示未提及，正文却要求生成积液阳性。这种冲突可能削弱模型对正确阳性提示的利用。当前总体指标不能区分漏报发生在分类环节还是生成环节。

### 标注 Prompt 对照组的逐例统计

单期对照在 737 例验证集上复测，CE-F1 为 **0.5059**，与原日志一致。下表按每例前 13 个病种统计，参考和生成报告均由 CheXbert 标注。

| 参考报告 | 预测 Prompt | 对照组生成报告写出阳性的比例 |
| --- | --- | ---: |
| 阳性 | `[BLA]` | **18 / 465（3.87%）** |
| 阳性 | `[POS]` | 820 / 896（91.52%） |
| 未提及 | `[POS]` | 439 / 551（79.67%） |
| 未提及 | `[BLA]` | 56 / 5,425（1.03%） |

这些数字来自[对照组复测](../../results/analysis_e5_prompt_val_2026-12-17/baseline.json)。E5 的六轮报告指标完整，但[逐例分析任务](../../results/analysis_e5_prompt_val_2026-12-17/analysis.log)未生成两组配对结果，因此无法据此比较共同漏报位置的补回率。

## 4. 复现

在仓库根目录运行，模式 `dq_e1_cross_lr5x_pred_ep1` 对应 `--cross_attn_lr_mult 5 --pred_prompt_start_epoch 1`。

```bash
EPOCHS=6 BATCH_SIZE=18 bash scripts/run_promptmrg_rad_dino_base_probs.sh 5 \
  results/repro_e5 \
  dq_e1_cross_lr5x_pred_ep1 data/mimic_cxr/base_probs.json 1.0
```

- 标注 Prompt 5×　[训练日志](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_2026-12-15/longitudinal.log) · [配置](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_2026-12-15/longitudinal/visual_backbone_config.json) · [DQ 配置](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_2026-12-15/longitudinal/disease_query_config.json) · [最佳权重](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_2026-12-15/longitudinal/model_best.pth)
- E5　[训练日志](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_pred_ep1_e5_2026-12-17/longitudinal.log) · [配置](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_pred_ep1_e5_2026-12-17/longitudinal/visual_backbone_config.json) · [DQ 配置](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_pred_ep1_e5_2026-12-17/longitudinal/disease_query_config.json) · [最佳权重](../../results/promptmrg_rad_dino_dq_e1_cross_lr5x_pred_ep1_e5_2026-12-17/longitudinal/model_best.pth)

[启动脚本](../../scripts/run_promptmrg_rad_dino_base_probs.sh) · [逐例分析脚本](../../scripts/eval_e5_prompt.py)
