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
| `cross_lr5x + cf_margin` | [promptmrg_rad_dino_cross_lr5x_2026-12-14](../results/promptmrg_rad_dino_cross_lr5x_2026-12-14/longitudinal/model_best.pth) | 最干净的控制变量验证（无门控/稀疏结构干扰） | [promptmrg_rad_dino_cross_lr5x_cf_margin_probe_2026-12-16](../results/promptmrg_rad_dino_cross_lr5x_cf_margin_probe_2026-12-16) |
| `cross_norm_gate_v1 + cf_margin` | [promptmrg_rad_dino_cross_norm_gate_v1_2026-12-15](../results/promptmrg_rad_dino_cross_norm_gate_v1_2026-12-15/longitudinal/model_best.pth) | 堵死归一化门控的常数偏置捷径，拉回侧别 F1 | [promptmrg_rad_dino_cross_norm_gate_v1_cf_margin_probe_2026-12-16](../results/promptmrg_rad_dino_cross_norm_gate_v1_cf_margin_probe_2026-12-16) |

---

## 三、核心方法

1. **视觉特征只编码一次**：冻结的 RAD-DINO 对当前 batch 跑一次前向，得到 `image_embeds`。
2. **批内错位构造假图前向**：沿 batch 维错位 `fake_image_embeds = torch.roll(image_embeds, shifts=1, dims=0)`，用相同的 Prompt 与正文 token 再跑一次 `text_decoder` 前向（保留梯度），分别计算真实与错位图像下的逐 token NLL（无 label smoothing）。
3. **局部关键语义词 Margin Loss**：仅在正文的**侧别词（`laterality`）与病灶词（`disease`）** token 集合 $\mathcal{T}$ 上施加 Hinge Margin Loss（过滤通用后缀子词及 Prompt/Pad token）：
   $$\mathcal{L}_{\text{cf}} = \lambda \cdot \frac{1}{|\mathcal{T}|}\sum_{t \in \mathcal{T}} \max\Big(0,\; m - \big(\text{NLL}_{\text{fake},t} - \text{NLL}_{\text{real},t}\big)\Big)$$
   最终总损失为 $\mathcal{L} = \mathcal{L}_{\text{lm}} + 4\cdot\mathcal{L}_{\text{cls}} + \mathcal{L}_{\text{cf}}$。

---

## 四、超参数与代码改动

- **探针续训超参**（见 [run_promptmrg_rad_dino_cf_margin_probe.sh](../scripts/run_promptmrg_rad_dino_cf_margin_probe.sh)）：
  - 损失超参：`cf_margin_weight = 0.5`，`cf_margin = 0.5`（nats），`cf_token_scope = laterality_disease`
  - 续训调度：`epochs = 2`，`batch_size = 18`，`init_lr = 2e-5`，`min_lr = 5e-6`，`warmup_lr = 1e-6`，`warmup_steps = 300`
  - Cross-Attention 组：`cross_attn_lr_mult = 5.0`，`cross_attn_min_lr = 2.5e-5`（`cross_norm_gate_v1` 额外保持 `cross_norm_gate_lr_mult = 10.0`）
- **代码改动清单**：
  - [models/blip.py](../models/blip.py)：添加侧别/病灶 token mask（`persistent=False` 保证推理兼容）与 `cf_margin` 前向损失计算。
  - [main_train.py](../main_train.py)：新增 `--cf_margin_weight`、`--cf_margin`、`--cf_token_scope` 参数，打印预训练权重加载匹配日志并保存 `cf_margin_config.json`。
  - [modules/trainer.py](../modules/trainer.py)：训练日志打印 `loss_cf`、`cf_gap` 与 `cf_lat_gap`。
  - [tests/test_cf_margin_loss.py](../tests/test_cf_margin_loss.py)：单元测试验证梯度回传、Hinge 饱和与权重键兼容性。

---

## 五、评测方案与对照基线

训练完成后对新 `model_best.pth` 执行两项评测：
- **Test 集端到端评测（Beam=3，2,058 例）**：`CE_F1`、`Laterality F1`（`left / right / bilateral`）及 NLG 指标（`eval_inference_visual_probe.py`）。
- **Val 集白盒因果体检（737 例）**：`exp2` 换图特征敏感度与 `exp3` 换图 `laterality / disease` $\Delta\text{NLL}$（`eval_prompt_cross_attn_depth.py`）。

| 模型 / 实验 | `CE_F1` | `Laterality F1` | `bilateral F1` | `exp3 lat ΔNLL` |
| :--- | :---: | :---: | :---: | :---: |
| `B0`: `cross_lr5x`（基线） | 0.5102 | 0.6711 | 0.4037 | +0.1587 |
| `B1`: `cross_lr5x + alpha=2.0`（推理放大上限） | 0.5164 | 0.6879 | 0.460 | — |
| `V1`: `cross_norm_gate_v1` | 0.5170 | 0.6604 | 0.3394 | *待补充* |
| `probe-1`: `cross_lr5x + cf_margin` | *训练中* | *训练中* | *训练中* | *训练中* |
| `probe-2`: `cross_norm_gate_v1 + cf_margin` | *训练中* | *训练中* | *训练中* | *训练中* |
