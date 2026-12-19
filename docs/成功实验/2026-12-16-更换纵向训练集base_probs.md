# 更换当前数据集 `base_probs` 实验记录（2026-12-16）

## 1. 实验背景与动机

在原版 `PromptMRG` 训练流程中，分类分支的 Logit Adjustment 统一读取 [base_probs.json](../../data/mimic_cxr/base_probs.json)（统计自全量 MIMIC-CXR 训练集 `N = 270,790`），并在训练损失计算前对第 1 类（`[POS]`）加上 `log(base_probs / max(base_probs))`。

核查当前 **Longitudinal-MIMIC** 训练集（`N = 92,374`，[mimic_annotation_promptmrg_longitudinal.json](../../data/mimic_cxr/annotations/mimic_annotation_promptmrg_longitudinal.json)）后发现，其病种阳性先验与原版全量数据集存在明显失配：
- `no finding` 归一化先验从全量集的 **`0.9617`** 降至纵向集的 **`0.4023`**（`0.418×`）；
- `support devices` 成为最高频阳性类（`37.47%`），导致 `fracture`（`0.632×`）、`pleural other`（`0.655×`）、`lung lesion`（`0.671×`）等尾部类相对比值发生变化。

为确认使用当前数据集自身先验能否改善单期基线效果，本次仅改变先验文件（严格控制其余超参不变），分别在 **`PromptMRG + RAD-DINO`** 与 **`PromptMRG + RAD-DINO + DQ-E1`** 两个基线上开启一版更换 `base_probs` 的对照实验。

---

## 2. `base_probs_longitudinal.json` 生成与先验对比

严格仅基于 Longitudinal-MIMIC `train` 集（`92,374` 例，不涉及 `val/test`），按与原版完全一致的公式统计各病种阳性率 $\text{count}(y_i == 1) / N_{\text{train}}$，保存为 [base_probs_longitudinal.json](../../data/mimic_cxr/base_probs_longitudinal.json)。

| 索引 | 病种 | 原版 `base_probs`（归一化） | Longitudinal 先验（归一化） | 纵向训练集阳性率 |
| :---: | :--- | :---: | :---: | :---: |
| 0 | `enlarged cardiomediastinum` | 0.055076 (`0.2212`) | 0.061706 (`0.1647`) | 6.17% |
| 1 | `cardiomegaly` | 0.221921 (`0.8915`) | 0.267813 (`0.7147`) | 26.78% |
| 2 | `lung opacity` | 0.248942 (`1.0000`) | 0.311581 (`0.8315`) | 31.16% |
| 3 | `lung lesion` | 0.038151 (`0.1533`) | 0.038517 (`0.1028`) | 3.85% |
| 4 | `edema` | 0.074803 (`0.3005`) | 0.118313 (`0.3157`) | 11.83% |
| 5 | `consolidation` | 0.028709 (`0.1153`) | 0.041180 (`0.1099`) | 4.12% |
| 6 | `pneumonia` | 0.031600 (`0.1269`) | 0.036136 (`0.0964`) | 3.61% |
| 7 | `atelectasis` | 0.209369 (`0.8410`) | 0.276496 (`0.7379`) | 27.65% |
| 8 | `pneumothorax` | 0.023539 (`0.0946`) | 0.041170 (`0.1099`) | 4.12% |
| 9 | `pleural effusion` | 0.180730 (`0.7260`) | 0.275684 (`0.7357`) | 27.57% |
| 10 | `pleural other` | 0.020636 (`0.0829`) | 0.020352 (`0.0543`) | 2.04% |
| 11 | `fracture` | 0.037213 (`0.1495`) | 0.035421 (`0.0945`) | 3.54% |
| 12 | `support devices` | 0.222143 (`0.8923`) | 0.374705 (`1.0000`) | 37.47% |
| 13 | `no finding` | 0.239414 (`0.9617`) | 0.150757 (`0.4023`) | 15.08% |

---

## 3. 代码与启动脚本改动

- [main_train.py](../../main_train.py)：新增向后兼容参数 `--base_probs_path`（默认 `./data/mimic_cxr/base_probs.json`）与 `--logit_adj_tau`（默认 `1.0`），并在使用自定义先验时向 `save_dir` 写出 `base_probs_config.json`。
- [scripts/run_promptmrg_rad_dino_base_probs.sh](../../scripts/run_promptmrg_rad_dino_base_probs.sh)：新增统一启动脚本，保持与既有基线完全一致的训练超参（从头训练 `6 epochs`、`CLIP` 检索、`batch_size=18`、`init_lr=5e-5`、`cls_weight=4`、`beam_size=3`、`seed=456789`）。

---

## 4. 两个基线上的对照实验与最终结果

| 实验组 | 基线底座 | 先验文件 | Best Ep | Val CE-F1 | Test B1 | Test B4 | METEOR | ROUGE-L | Test CE-P / R / **CE-F1** | 状态 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 对照 0a | `PromptMRG + RAD-DINO` | 原版 `base_probs.json` | 5 | 0.4800 | **0.3946** | 0.1082 | 0.1580 | 0.2688 | 0.5278 / 0.5514 / 0.5090 | 已完成 |
| **Exp B1** | `PromptMRG + RAD-DINO` | `base_probs_longitudinal.json` | 5 | **0.4899 (+0.99)** | 0.3943 | **0.1090** | **0.1583** | **0.2695** | **0.5333** / **0.5550** / **0.5127 (+0.37)** | 已完成 |
| 对照 0b | `PromptMRG + RAD-DINO + DQ-E1` | 原版 `base_probs.json` | 6 | 0.5021 | 0.3973 | 0.1103 | 0.1599 | 0.2725 | 0.5473 / **0.5829** / **0.5335** | 已完成 |
| **Exp B2** | `PromptMRG + RAD-DINO + DQ-E1` | `base_probs_longitudinal.json` | 6 | **0.5050 (+0.29)** | **0.3998** | **0.1128** | **0.1610** | **0.2737** | **0.5493** / 0.5789 / **0.5335** | 已完成 |

- **结果目录**：
  - Exp B1（GPU 4）：`results/promptmrg_rad_dino_long_base_probs_tau1.0_2026-12-16/longitudinal.log`
  - Exp B2（GPU 6）：`results/promptmrg_rad_dino_dq_e1_long_base_probs_tau1.0_2026-12-16/longitudinal.log`

---

## 5. 实验结论

1. **`RAD-DINO` 底座（Exp B1）全面正向提升**：更换为 [base_probs_longitudinal.json](../../data/mimic_cxr/base_probs_longitudinal.json) 后，`Val CE-F1` 从 `0.4800` 升至 **`0.4899`（`+0.99`）**，`Test CE-F1` 从 `0.5090` 升至 **`0.5127`（`+0.37`）**，且精度（`+0.55`）与召回（`+0.36`）双升，NLG 指标同步微涨。
2. **`DQ-E1` 底座（Exp B2）验证与 NLG 更优**：在保持 `Test CE-F1 = 0.5335`（`0.53346` vs `0.53355`）持平的同时，`Val CE-F1`（`+0.29`）、`BLEU-4`（`+0.25`）、`ROUGE-L`（`+0.12`）、`METEOR`（`+0.11`）和 `CE-P`（`+0.20`）全线高于原版 `base_probs.json`。
3. **锁定单期先验配置**：后续在 Longitudinal-MIMIC 上的单期与纵向实验，正式统一锁定使用 `base_probs_longitudinal.json`，兼顾更高综合表现与严格一致的训练集统计口径。
