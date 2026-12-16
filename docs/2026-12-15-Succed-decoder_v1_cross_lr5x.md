# Decoder v1 实验记录：PromptMRG + Rad-DINO + Cross-Attention 5x LR

## 1. 实验基本信息

| 项目 | 配置详情 |
| :--- | :--- |
| **实验名称** | Decoder v1 — `PromptMRG + Rad-DINO + Cross-Attention 5x LR` |
| **对照基线** | `PromptMRG + Rad-DINO (1x LR)` |
| **数据集** | MIMIC-CXR（`longitudinal` split：train 92,374 / val 737 / test 2,058） |
| **视觉编码器** | `configs/rad_dino_518.json`（Rad-DINO, `image_size=518`, `grid_size=14` → 196 visual tokens, `pool_mode=conv`, `output_width=2048`, `freeze_backbone=true`, `global_pool=cls`, `use_bf16_for_frozen_backbone=true`, `max_grad_norm=1.0`） |
| **解码器** | `bert-base-uncased`（12 layers, `add_cross_attention=True`, `is_decoder=True`） |
| **训练超参** | 6 epochs，`batch_size=18`（5,131 steps/epoch），`init_lr=5e-5`，`min_lr=5e-6`，`warmup_lr=5e-7`，`warmup_steps=2000`，`weight_decay=0.05`，`cls_weight=4`，`clip_k=21`，`beam_size=3`，`gen_min_len=100`，`gen_max_len=150`，`monitor_metric=ce_f1` |
| **核心改动** | `--cross_attn_lr_mult 5.0`（decoder `crossattention` 参数峰值学习率为 `2.5e-4`，对照基线为 `1.0` 即 `5e-5`） |
| **对照日志（1x）** | `results/promptmrg_rad_dino_2026-12-14/longitudinal.log` |
| **v1 日志（5x）** | `results/promptmrg_rad_dino_cross_lr5x_2026-12-14/longitudinal.log` |
| **深度诊断探针** | `results/analysis_prompt_cross_attn_depth_2026-12-14/rad_dino_1x_summary.json`、`rad_dino_5x_summary.json` |
| **推理缩放探针** | `results/analysis_inference_visual_probe_test_beam3_2026-12-15/summary.json` |

---

## 2. 实验思路与动机

1. **参数初始化不对称**：`bert-base-uncased` 预训练权重仅包含单模态 self-attention 与 FFN；decoder 全部 12 层的 `crossattention`（Query/Key/Value/Output 投影及对应 LayerNorm）均为随机初始化。
2. **统一学习率更新偏慢**：在仅有 6 个 epoch 的微调周期内，若 `crossattention` 与预训练 BERT 主干共享 `5e-5` 的较保守学习率，随机初始化的跨模态注意力参数收敛偏慢，decoder 容易依赖语言先验完成文本生成，从而欠利用 Rad-DINO 提取的细粒度视觉特征。
3. **v1 最小干预方案**：不改动网络拓扑结构，仅通过 `--cross_attn_lr_mult 5.0` 将 decoder `crossattention` 组的学习率提升至 `2.5e-4`（其余主干参数保持 `5e-5`），观察跨模态交互强度及最终生成与临床指标的变化。

---

## 3. 完整实验结果对比（`PromptMRG + Rad-DINO: lr1x` vs `v1 cross_lr5x`）

### 3.1 Validation 集指标（Best w.r.t `val_ce_f1`，均为 Epoch 5，N = 737）

| 指标 | 基线 `Rad-DINO (1x)` | v1 `Rad-DINO (5x)` | 差值 (`5x - 1x`) |
| :--- | :---: | :---: | :---: |
| `train_loss` | 4.6616 | **4.6362** | -0.0254 |
| `val_BLEU_1` | 0.3678 | **0.3708** | +0.0031 |
| `val_BLEU_2` | 0.2273 | **0.2297** | +0.0024 |
| `val_BLEU_3` | 0.1506 | **0.1525** | +0.0019 |
| `val_BLEU_4` | 0.1048 | **0.1062** | +0.0014 |
| `val_METEOR` | 0.1651 | **0.1655** | +0.0004 |
| `val_ROUGE_L` | **0.2758** | 0.2757 | -0.0001 |
| `val_ce_precision` | 0.4893 | **0.4924** | +0.0030 |
| `val_ce_recall` | **0.5227** | 0.5174 | -0.0053 |
| `val_ce_f1` | **0.4800** | 0.4797 | -0.0003 |

### 3.2 Test 集指标（Best w.r.t `val_ce_f1`，Epoch 5，N = 2,058；附 v1 Epoch 6 参考）

| 指标 | 基线 `Rad-DINO (1x, Ep5)` | v1 `Rad-DINO (5x, Ep5)` | 差值 (`5x Ep5 - 1x Ep5`) | v1 `5x (Ep6 末轮参考)` |
| :--- | :---: | :---: | :---: | :---: |
| `test_BLEU_1` | 0.3946 | **0.3990** | +0.0045 | 0.3963 |
| `test_BLEU_2` | 0.2384 | **0.2419** | +0.0035 | 0.2397 |
| `test_BLEU_3` | 0.1557 | **0.1583** | +0.0026 | 0.1573 |
| `test_BLEU_4` | 0.1082 | **0.1104** | +0.0022 | 0.1103 |
| `test_METEOR` | 0.1580 | **0.1597** | +0.0017 | 0.1593 |
| `test_ROUGE_L` | 0.2688 | **0.2714** | +0.0026 | 0.2714 |
| `test_ce_precision` | 0.5278 | 0.5278 | +0.0000 | **0.5303** |
| `test_ce_recall` | 0.5514 | **0.5525** | +0.0010 | 0.5501 |
| `test_ce_f1` | 0.5090 | **0.5092** | +0.0002 | **0.5110** |

### 3.3 Cross-Attention 深度与空间集中度诊断对比（Val 737 样本，196 visual tokens）

| Token 分组 | 模型 | 层段 | `cross_over_h_ratio` | `cross_over_self_ratio` | `cross_entropy_norm` | `cross_top1` | `cross_top5` | `cross_top10` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `prompt_all` | `1x` | overall | 0.0715 | 0.7437 | 0.9785 | 0.0150 | 0.0640 | 0.1152 |
| `prompt_all` | `5x` | overall | **0.0966** | **1.0419** | **0.9765** | **0.0208** | **0.0774** | **0.1316** |
| `prompt_all` | `1x` | `early_0_3` | 0.0639 | - | 0.9872 | 0.0118 | - | 0.0986 |
| `prompt_all` | `1x` | `mid_4_7` | 0.0505 | - | 0.9869 | 0.0106 | - | 0.0930 |
| `prompt_all` | `1x` | `late_8_11` | 0.1001 | - | 0.9614 | 0.0226 | - | 0.1540 |
| `prompt_all` | `5x` | `early_0_3` | 0.0963 | - | 0.9806 | 0.0196 | - | 0.1244 |
| `prompt_all` | `5x` | `mid_4_7` | 0.0559 | - | 0.9882 | 0.0126 | - | 0.0982 |
| `prompt_all` | `5x` | `late_8_11` | 0.1374 | - | 0.9606 | 0.0302 | - | 0.1722 |
| `body_all` | `1x` | overall | 0.0799 | 0.4045 | 0.9864 | 0.0120 | 0.0536 | 0.0992 |
| `body_all` | `5x` | overall | **0.1089** | **0.5632** | **0.9829** | **0.0171** | **0.0674** | **0.1173** |
| `body_all` | `1x` | `early_0_3` | 0.0664 | - | 0.9883 | 0.0107 | - | 0.0935 |
| `body_all` | `1x` | `mid_4_7` | 0.0683 | - | 0.9882 | 0.0109 | - | 0.0938 |
| `body_all` | `1x` | `late_8_11` | 0.1049 | - | 0.9828 | 0.0143 | - | 0.1103 |
| `body_all` | `5x` | `early_0_3` | 0.0890 | - | 0.9866 | 0.0152 | - | 0.1081 |
| `body_all` | `5x` | `mid_4_7` | 0.0920 | - | 0.9847 | 0.0161 | - | 0.1135 |
| `body_all` | `5x` | `late_8_11` | 0.1458 | - | 0.9774 | 0.0200 | - | 0.1302 |

### 3.4 延伸探针：v1 推理期高层（8–11 层）Cross-Attention 缩放（Test 2,058 样本，beam=3）

| 指标 | `alpha = 1.0` | `alpha = 1.5` | `alpha = 2.0` | 增量 (`2.0 - 1.0`) |
| :--- | :---: | :---: | :---: | :---: |
| `BLEU_1` | 0.3990 | 0.4037 | **0.4071** | +0.0081 |
| `BLEU_2` | 0.2414 | 0.2461 | **0.2483** | +0.0069 |
| `BLEU_3` | 0.1577 | 0.1622 | **0.1632** | +0.0055 |
| `BLEU_4` | 0.1099 | **0.1139** | **0.1139** | +0.0040 |
| `METEOR` | 0.1599 | 0.1616 | **0.1620** | +0.0022 |
| `ROUGE_L` | 0.2711 | 0.2754 | **0.2765** | +0.0054 |
| `ce_precision` | 0.5306 | 0.5325 | **0.5332** | +0.0027 |
| `ce_recall` | 0.5522 | 0.5545 | **0.5619** | +0.0097 |
| `ce_f1` | 0.5102 | 0.5127 | **0.5164** | +0.0062 |
| `lat_micro_precision` | 0.6766 | 0.6851 | **0.6874** | +0.0108 |
| `lat_micro_recall` | 0.6657 | 0.6779 | **0.6884** | +0.0227 |
| `lat_micro_f1` | 0.6711 | 0.6815 | **0.6879** | +0.0168 |
| `left` (`P / R / F1`) | 0.6970 / 0.6241 / 0.6586 | **0.7082** / 0.6498 / **0.6778** | 0.6897 / **0.6640** / 0.6766 | +0.0180 (F1) |
| `right` (`P / R / F1`) | 0.7250 / **0.7851** / 0.7539 | 0.7383 / 0.7746 / 0.7560 | **0.7536** / 0.7761 / **0.7647** | +0.0109 (F1) |
| `bilateral` (`P / R / F1`) | 0.4254 / 0.3840 / 0.4037 | 0.4372 / 0.4339 / 0.4355 | **0.4570** / **0.4638** / **0.4604** | **+0.0567 (F1)** |

---

## 4. 精简客观分析

1. **NLG 稳定增益，CE-F1 整体基本持平**：`cross_lr5x` 使训练损失由 4.6616 降至 4.6362，Test 集全套 NLG 指标一致性提升（BLEU-1 +0.0045，BLEU-4 +0.0022，ROUGE-L +0.0026，METEOR +0.0017）；在 `val_ce_f1` 最优轮次（Ep5）下 `test_ce_f1` 基本持平（0.5090 → 0.5092），Ep6 末轮升至 0.5110。这表明调高跨模态学习率能有效改善视觉-语言初步对齐与表述流畅度，但尚不足以显著突破临床准确率的瓶颈。
2. **跨模态残差写入增强，但仍受限于两大结构性瓶颈**：
   - **空间注意力依然过平**：虽然 `5x` 将 `body_all` 的 `cross_over_h_ratio` 提升了 36.3%（0.0799 → 0.1089）、`top10` 权重和从 0.0992 提至 0.1173，但 196 个 patch 上的归一化熵 `cross_entropy_norm` 仍高达 **0.9829**（接近均匀分布），细粒度病灶与解剖位置信号仍被大量背景 patch 稀释。
   - **视觉写入强度偏弱**：推理期仅对 8–11 层 cross-attention 输出乘以 `alpha=2.0`，即可在不重训的情况下让 NLG（BLEU-4 0.1099 → 0.1139，ROUGE-L 0.2711 → 0.2765）、CE-F1（0.5102 → 0.5164）以及 Laterality micro-F1（0.6711 → 0.6879，其中 `bilateral` F1 大幅提升 +0.0567）全线走高，直接证明标准 Softmax + 固定残差连接在训练中存在明显的跨模态信号利用不足。
3. **定位**：v1 验证了 `cross_lr5x` 的有效性并暴露了“空间注意力过平 + 写入强度受限且缺乏 token 自适应调节”的明确瓶颈，是后续 **Decoder v2（稀疏门控跨模态注意力）** 最干净的对照基线。
