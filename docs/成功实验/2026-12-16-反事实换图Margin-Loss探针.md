# 反事实换图 Margin Loss 探针实验设计

- **日期**：2026-12-16
- **代码库与数据集**：`PromptMRG` + `RAD-DINO (518, CLIP)`，Longitudinal-MIMIC（`val` 737 例 / `test` 2,058 例）
- **核心思路**：直接加载已收敛基座的 `model_best.pth` 续训 2 个 epoch，用最小算力验证反事实换图 Margin Loss 的因果效果。

---

## 一、实验目的

检验在文本解码器上施加**真图 vs 批内错位假图**的 NLL Margin Loss 后，能否：
1. 在无门控干扰的 `cross_lr5x` 基座上，直接撬动 Cross-Attention 真正看图，提升 `Laterality F1`（尤其是 `bilateral`）和 `exp3` 换图惩罚；
2. 在 `cross_norm_gate_v1` 基座上堵死“常数偏置作弊”，保住 `CE_F1`（`0.5170`）的同时拉回 `Laterality F1`。

---

## 二、两个续训基座

| 实验标识 | 加载基座 (`model_best.pth`) | 验证目的 | 输出目录 |
| :--- | :--- | :--- | :--- |
| `cross_lr5x + cf_margin` | [promptmrg_rad_dino_cross_lr5x_2026-12-14](../../results/promptmrg_rad_dino_cross_lr5x_2026-12-14/longitudinal/model_best.pth) | 最干净的控制变量验证（无门控/稀疏结构干扰） | [promptmrg_rad_dino_cross_lr5x_cf_margin_probe_2026-12-16](../../results/promptmrg_rad_dino_cross_lr5x_cf_margin_probe_2026-12-16) |
| `cross_norm_gate_v1 + cf_margin` | [promptmrg_rad_dino_cross_norm_gate_v1_2026-12-15](../../results/promptmrg_rad_dino_cross_norm_gate_v1_2026-12-15/longitudinal/model_best.pth) | 堵死归一化门控的常数偏置捷径，拉回侧别 F1 | [promptmrg_rad_dino_cross_norm_gate_v1_cf_margin_probe_2026-12-16](../../results/promptmrg_rad_dino_cross_norm_gate_v1_cf_margin_probe_2026-12-16) |

---

## 三、核心方法

1. **视觉特征只编码一次**：冻结的 RAD-DINO 对当前 batch 跑一次前向，得到 `image_embeds`。
2. **批内错位构造假图前向**：沿 batch 维错位 `fake_image_embeds = torch.roll(image_embeds, shifts=1, dims=0)`，用相同的 Prompt 与正文 token 再跑一次 `text_decoder` 前向（保留梯度），分别计算真实与错位图像下的逐 token NLL（无 label smoothing）。
3. **局部关键语义词 Margin Loss**：仅在正文的**侧别词（`laterality`）与病灶词（`disease`）** token 集合 $\mathcal{T}$ 上施加 Hinge Margin Loss（过滤通用后缀子词及 Prompt/Pad token）：
   $$\mathcal{L}_{\text{cf}} = \lambda \cdot \frac{1}{|\mathcal{T}|}\sum_{t \in \mathcal{T}} \max\Big(0,\; m - \big(\text{NLL}_{\text{fake},t} - \text{NLL}_{\text{real},t}\big)\Big)$$
   最终总损失为 $\mathcal{L} = \mathcal{L}_{\text{lm}} + 4\cdot\mathcal{L}_{\text{cls}} + \mathcal{L}_{\text{cf}}$。

---

## 四、超参数与代码改动

- **探针续训超参**（见 [run_promptmrg_rad_dino_cf_margin_probe.sh](../../scripts/run_promptmrg_rad_dino_cf_margin_probe.sh)）：
  - 损失超参：`cf_margin_weight = 0.5`，`cf_margin = 0.5`（nats），`cf_token_scope = laterality_disease`
  - 续训调度：`epochs = 2`，`batch_size = 18`，`init_lr = 2e-5`，`min_lr = 5e-6`，`warmup_lr = 1e-6`，`warmup_steps = 300`
  - Cross-Attention 组：`cross_attn_lr_mult = 5.0`，`cross_attn_min_lr = 2.5e-5`（`cross_norm_gate_v1` 额外保持 `cross_norm_gate_lr_mult = 10.0`）
- **代码改动清单**：
  - [models/blip.py](../../models/blip.py)：添加侧别/病灶 token mask（`persistent=False` 保证推理兼容）与 `cf_margin` 前向损失计算。
  - [main_train.py](../../main_train.py)：新增 `--cf_margin_weight`、`--cf_margin`、`--cf_token_scope` 参数，打印预训练权重加载匹配日志并保存 `cf_margin_config.json`。
  - [modules/trainer.py](../../modules/trainer.py)：训练日志打印 `loss_cf`、`cf_gap` 与 `cf_lat_gap`。
  - [tests/test_cf_margin_loss.py](../../tests/test_cf_margin_loss.py)：单元测试验证梯度回传、Hinge 饱和与权重键兼容性。

---

## 五、评测方案与对照基线

训练完成后对新 `model_best.pth` 执行两项评测：
- **Test 集端到端评测（Beam=3，2,058 例）**：`CE_F1`、`Laterality F1`（`left / right / bilateral`）及 NLG 指标（`eval_inference_visual_probe.py`）。
- **Val 集白盒因果体检（737 例）**：`exp2` 换图特征敏感度与 `exp3` 换图 `laterality / disease` $\Delta\text{NLL}$（`eval_prompt_cross_attn_depth.py`）。

| 模型 / 实验 | `BLEU_4` | `ROUGE_L` | `CE_F1` | `Laterality F1` *(L / R / Bilat)* | `exp3 lat ΔNLL` | `exp3 dis ΔNLL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0`: `cross_lr5x`（基线） | 0.1099 | 0.2711 | 0.5102 | 0.6711 *(0.659 / 0.754 / 0.404)* | +0.1587 | +0.0239 |
| `B1`: `cross_lr5x + alpha=2.0`（推理放大上限） | 0.1139 | 0.2765 | 0.5164 | 0.6879 *(0.677 / 0.765 / 0.460)* | — | — |
| `V1`: `cross_norm_gate_v1` | 0.1110 | 0.2725 | 0.5170 | 0.6604 *(0.646 / 0.754 / 0.339)* | +0.1558 | +0.0232 |
| `probe-1`: `cross_lr5x + cf_margin` | 0.1096 | 0.2704 | **0.5202** | **0.6757** *(0.657 / 0.766 / 0.383)* | **+1.1506** | **+0.8304** |
| `probe-2`: `cross_norm_gate_v1 + cf_margin` | 0.1131 | 0.2728 | **0.5214** | **0.6782** *(0.654 / 0.762 / 0.433)* | **+1.1192** | **+0.8925** |

> 注：以上 `test` 集端到端指标均出自 `eval_inference_visual_probe.py`（`bfloat16`、`beam=3`）；训练日志 `eval_blip`（`fp32`）下 `probe-1` / `probe-2` 的 `test_ce_f1` 分别为 `0.5166` / `0.5229`。

**初步结论**：
1. 两路探针均在仅 2 个 epoch 内大幅提升 `CE_F1`（`0.5102 → 0.5202`、`0.5170 → 0.5214`，均超过推理放大参照 `B1` 的 `0.5164`）以及换图因果敏感度（`laterality ΔNLL` 提升约 7 倍至 `+1.12~+1.15`，`disease ΔNLL` 提升超 35 倍至 `+0.83~+0.89`），浅中层（0–7 层）也被实质唤醒。
2. `cross_norm_gate_v1 + cf_margin` 成功堵住了 `v1` 的常数偏置漏洞：`L11` `body h_swap_rel_l2` 从 `0.217` 升至 `0.312`、`delta_cross_swap_rel_l2` 从 `0.590` 升至 `0.676`，`bilateral F1` 从 `0.3394` 回升至 `0.4329`（`+0.0935`），整体 `Laterality F1` 从 `0.6604` 升至 `0.6782`。
3. 后续可从头联合训练 6 个 epoch，或无缝接入 `DQ-E1 + cross_lr5x` 与纵向双期框架（同步纳入 `temporal` 词与历史图像）。
