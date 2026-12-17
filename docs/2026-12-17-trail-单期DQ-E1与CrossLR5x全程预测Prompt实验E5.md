# 2026-12-17 · E5 从第一轮开始使用预测 Prompt

**实验问题**　训练时让 Decoder 从第一批就接触分类器的真实错误，能否让它在 Prompt 漏报时补写病灶，同时保留正确的疾病提示？

## 1. 动机

全程使用标注 Prompt 时，Decoder 很少遇到“参考报告有积液，Prompt 却为 `[BLA]`”的情况。之前的 [Pred Prompt EP2](../results/promptmrg_rad_dino_pred_prompt_ep2_2026-12-15/longitudinal.log) 在第一轮使用标注，第二轮一次性切换到预测，验证集 CE-F1 从 0.4235 降至 0.3572。E5 从第一轮就使用预测，避免中途切换。EP2 没有使用 DQ-E1，仅作背景参考。

## 2. 实验设计

沿用 **RAD-DINO + 单期 DQ-E1 + Decoder Cross-Attention 5 倍学习率**。两组使用相同的初始化配置，独立训练 6 轮，只改变训练时 18 个疾病 Prompt 的来源。

| 实验 | 第 1–6 轮训练 | 验证和测试 |
| --- | --- | --- |
| [已有对照](../results/promptmrg_rad_dino_dq_e1_cross_lr5x_2026-12-15/longitudinal.log) | 100% 标注 Prompt | 预测 Prompt |
| E5 | 100% 预测 Prompt | 预测 Prompt |

每个病种取当前分类器在类别先验调整前的 `argmax`，替换 `[DEC]` 后的 18 个位置。真实标签继续监督分类，正文仍用真实报告训练。生成损失不通过离散选择回传到分类头，沿用 $\mathcal L=\mathcal L_{\mathrm{LM}}+4\mathcal L_{\mathrm{cls}}$。[训练实现](../models/blip.py#L353)

- 使用原始纵向划分的全部 92,374 / 737 / 2,058 个样本。单期模型读取当前片和 CLIP 检索特征，不接入历史图文、K/V 增量或 E4 进展监督。
- 沿用对照的 `base_probs.json`、CLIP Top-21、batch size 18、随机种子 456789 和 Beam 3。预热 2,000 步，基础峰值学习率 $5\times10^{-5}$，仅 Decoder Cross-Attention 峰值为 $2.5\times10^{-4}$。

## 3. 如何判断有效

按验证集报告 CE-F1 选模。已有对照选中第 5 轮，测试集 BLEU-4、METEOR、ROUGE-L、CE-F1 分别为 **0.1146、0.1626、0.2766、0.5211**。

单期对照在 737 例验证集上复测，CE-F1 为 **0.5059**，与原日志一致。下表按每例前 13 个病种统计，参考和生成报告均由 CheXbert 标注。

| 参考报告 | 预测 Prompt | 对照组生成报告写出阳性的比例 |
| --- | --- | ---: |
| 阳性 | `[BLA]` | **18 / 465（3.87%）** |
| 阳性 | `[POS]` | 820 / 896（91.52%） |
| 未提及 | `[POS]` | 439 / 551（79.67%） |
| 未提及 | `[BLA]` | 56 / 5,425（1.03%） |

E5 重点看两组都把同一病例、同一阳性病种预测成 `[BLA]` 时，谁能补回更多，同时检查正确 `[POS]` 的保留率。若参考未提及的病种也普遍写得更多，补回率上升可能只是模型更常写阳性。仅凭这些比例还不能判断模型是否利用图像纠错。

## 4. 复现

在仓库根目录运行，模式 `dq_e1_cross_lr5x_pred_ep1` 对应 `--cross_attn_lr_mult 5 --pred_prompt_start_epoch 1`。

```bash
bash scripts/run_promptmrg_rad_dino_base_probs.sh 5 \
  results/promptmrg_rad_dino_dq_e1_cross_lr5x_pred_ep1_e5_2026-12-17 \
  dq_e1_cross_lr5x_pred_ep1 data/mimic_cxr/base_probs.json 1.0
```

[E5 训练日志](../results/promptmrg_rad_dino_dq_e1_cross_lr5x_pred_ep1_e5_2026-12-17/longitudinal.log) · [启动脚本](../scripts/run_promptmrg_rad_dino_base_probs.sh)

两组训练完成后运行 `python scripts/eval_e5_prompt.py`，在 `results/analysis_e5_prompt_val_2026-12-17/comparison.json` 中查看分组统计和共同位置的配对结果。
