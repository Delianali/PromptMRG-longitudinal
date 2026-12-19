# Cross-Attention 归一化门控-v1 实验设计方案

- **实验名称**：Cross-Attention 归一化门控-v1（建议配置与实验标识：`rad_dino_cross_norm_gate_v1`）
- **记录日期**：2026-12-15
- **代码库与底座**：`PromptMRG` + `RAD-DINO CrossLR-5x`（`bert-base-uncased` 12 层解码器）
- **数据集**：Longitudinal-MIMIC（`val` 737 例 / `test` 2,058 例）

---

## 一、 实验背景与问题定义

基于前期对 `PromptMRG` 系列模型的白盒因果体检与推理期探测，当前架构在“解码器如何利用视觉信息”上存在三个客观现象：

1. **视觉残差幅值明显偏小**：
   - 在 [med.py](../../models/med.py#L241-L252) 的 `BertSelfOutput` 中，Cross-Attention 采用直接残差相加 `LayerNorm(ΔCross + H_self)`。
   - 白盒体检数据显示，在 `RAD-DINO CrossLR-5x` 上，文本主干隐状态 `||H_self||` 均值约为 `26–37`（`prompt_all` / `body_all`），而视觉残差 `||ΔCross||` 均值仅为 `2.87`（`body_all`）和 `3.43`（`prompt_all`），相对占比 `||ΔCross|| / ||H_self||` 仅 `0.0966–0.1089`（约 10%）。
   - 权重层面，即使将 Cross-Attention 学习率提高至 `5x`，`crossattention.output.dense.weight` 的全层平均 Frobenius 范数（`15.66`）仍明显低于同层预训练 Self-Attention 的 `attention.output.dense.weight`（`23.36`）。
2. **浅中层（0–7 层）几乎处于因果空转状态**：
   - 分层换图因果体检（[eval_prompt_cross_attn_depth.py](../../scripts/eval_prompt_cross_attn_depth.py) 的 `exp3`）表明：在 `RAD-DINO CrossLR-5x` 中，将前 4 层（`swap_early_0_3`）或中 4 层（`swap_mid_4_7`）替换为其他样本的图像特征，正文 NLL 几乎没有变化（`1.3550 → 1.3574 / 1.3570`）；只有替换后 4 层（`swap_late_8_11`）时，NLL 才明显上升至 `1.4095`。
3. **推理期放大实证有效，验证了“视觉信号存在但被压扁”**：
   - **推理期 `test` 集（2,058 例，Beam=3）实测**（[summary.json](../../results/analysis_inference_visual_probe_test_beam3_2026-12-15/summary.json)）：在不改权重、不重训的前提下，仅在推理时将 8–11 层的 `ΔCross` 乘以缩放系数 $\alpha \in \{1.5, 2.0\}$，各项指标稳定正向提升：

| 条件（8–11 层 $\Delta\text{Cross}$ 缩放） | `BLEU_4` | `ROUGE_L` | `METEOR` | `CE_P` | `CE_R` | `CE_F1` | `Laterality F1` *(L / R / Bilat)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `beam3_alpha_1.0`（原模型基线） | 0.1099 | 0.2711 | 0.1599 | 0.5306 | 0.5522 | **0.5102** | **0.6711** *(0.659 / 0.754 / 0.404)* |
| `beam3_alpha_1.5` | **0.1139** | 0.2754 | 0.1616 | 0.5325 | 0.5545 | **0.5127** | 0.6815 *(0.678 / 0.756 / 0.436)* |
| `beam3_alpha_2.0` | **0.1139** | **0.2765** | **0.1620** | **0.5332** | **0.5619** | **0.5164** | **0.6879** *(0.677 / 0.765 / 0.460)* |

   - 与此同时，在 `val` 集（737 例，Greedy）上测试词表 logits 相减的 VCD 对比解码（[summary.json](../../results/analysis_inference_visual_probe_2026-12-15/summary.json)）则出现小幅下降（`CE_F1` 从 `0.4797` 降至 `0.4749 / 0.4747`，`Laterality F1` 从 `0.6639` 降至 `0.6447 / 0.6353`），说明直接在特征空间调节 Cross-Attention 残差占比显著优于词表级对比相减。

**v1 实验核心目标**：将“提高 Cross-Attention 视觉残差占比”从推理期的静态手动放大，推进为**训练期全 12 层可学习的归一化门控融合**，重点回答两个问题：
1. 当全 12 层以相同机制和相同起点训练时，前 8 层 Cross-Attention 能否被真正唤醒、产生实质的图像因果贡献；
2. 训练期端到端联合适应后，测试集临床指标（`CE_F1`）与侧别定位指标（`Laterality F1`）能否进一步超过基线 `B0`（`0.5102 / 0.6711`）和推理期放大参考线 `B1`（`0.5164 / 0.6879`）。

---

## 二、 核心方法设计

### 1. 模块位置与兼容性
改动仅局限在 [models/med.py](../../models/med.py#L241-L252) 的 `BertSelfOutput` 中，且通过配置开关控制（**仅当 `is_cross_attention=True` 且开启 `cross_norm_gate` 时生效**）。默认关闭时与原代码完全等价，确保已有 checkpoint 向后兼容。

### 2. 前向计算公式与运算顺序
对于第 $l \in \{0, 1, \dots, 11\}$ 层解码器中的 Cross-Attention 输出支路：

1. **投影后先做无仿射参数归一化（`LN_no-affine`），再过 Dropout**：
   $$\widetilde{\Delta\text{Cross}}_l = \mathrm{Dropout}\!\Big(\mathrm{LN}_{\text{no-affine}}\!\big(\mathrm{Dense}_l(\text{AttnOut}_l)\big)\Big)$$
   其中 $\mathrm{LN}_{\text{no-affine}} = \text{nn.LayerNorm}(\text{hidden\_size},\ \text{eps}=\text{layer\_norm\_eps},\ \text{elementwise\_affine}=\text{False})$。
2. **逐层独立有界门控**：每层引入 1 个可学习标量参数 $\theta_l$（12 层共新增 12 个标量），通过有界 Sigmoid 映射到 $[g_{\min}, g_{\max}]$：
   $$g_l = g_{\min} + (g_{\max} - g_{\min}) \cdot \sigma(\theta_l)$$
   **v1 设定值**：
   - $g_{\min} = 0.05$（5% 保底，防止训练早期被压回 0）
   - $g_{\max} = 0.50$（50% 封顶，保证文本主干至少占一半）
   - $g_l^{(0)} = 0.10$（全 12 层统一从 10% 起步，对应 $\theta_l^{(0)} = \ln\!\left(\frac{0.10 - 0.05}{0.50 - 0.10}\right) = \ln(1/8) \approx -2.0794$）
3. **互补加权融合并过外层 LayerNorm**：
   $$H_{\text{out}, l} = \mathrm{LayerNorm}\!\Big((1 - g_l) \cdot H_{\text{self}, l} + g_l \cdot \widetilde{\Delta\text{Cross}}_l\Big)$$

### 3. 关键设计理由
- **为什么必须用 `elementwise_affine=False`**：若只加可学习标量 $\alpha$ 而不做归一化，模型可以通过同步缩小 `Dense` 输出权重或 `LayerNorm` 的可学习缩放参数 $\gamma$ 来抵消门控；去掉仿射参数后，输出向量的 L2 范数被硬锁定在 $\sqrt{768} \approx 27.7$，与 $H_{\text{self}, l}$ 处于同一量级，$g_l$ 的变化才能真实等价于视觉信号在残差流中的能量占比。
- **为什么先归一化再 Dropout**：先 `LN_no-affine` 再 `Dropout` 可避免训练时随机置零干扰归一化方差统计，保持训练与推理期的数值尺度一致。
- **为什么不对 $H_{\text{self}, l}$ 额外做一次 LN**：$H_{\text{self}, l}$ 刚经过同层 `attention.output.LayerNorm`，本身已完成归一化并保留了预训练 BERT 的仿射尺度，不额外修改可保护预训练语言建模主干。

---

## 三、 训练配置与控制变量

### 1. 基础训练超参（严格对齐 `RAD-DINO CrossLR-5x`）
除新增的归一化门控开关与门控标量优化组外，所有训练与模型超参保持完全一致：
- **视觉骨干**：`configs/rad_dino_518.json`（`518×518`，`14×14 = 196` tokens，冻结骨干）
- **数据与检索**：Longitudinal-MIMIC，`retrieval_source = clip`，`clip_k = 21`
- **训练超参**：`epochs = 6`，`batch_size = 18`，`init_lr = 5e-5`，`min_lr = 5e-6`，`warmup_lr = 5e-7`，`warmup_steps = 2000`，`weight_decay = 0.05`，`cls_weight = 4`，`seed = 456789`
- **推理解码配置**：`beam_size = 3`，`gen_max_len = 150`，`gen_min_len = 100`

### 2. 优化器分组设置（无需额外重跑 `10x` 基线）
- **预训练文本主干与视觉投影等原有参数**：`lr_mult = 1.0`（`init_lr = 5e-5`），`weight_decay = 0.05`。
- **Cross-Attention 本体参数**（12 层 `Q / K / V / dense` 及外层 `LayerNorm`）：**维持 `cross_attn_lr_mult = 5.0`**（`2.5e-4`），`weight_decay = 0.05`，与 `RAD-DINO CrossLR-5x` 基线完全对齐，因此无需额外跑 `10x` 学习率基线。
- **新增 12 个门控标量 $\theta_0 \sim \theta_{11}$**：
  - 学习率倍率为 **`10x`**（`5e-4`，用于补偿 Sigmoid 在起点 `g=0.10` 处较小的局部导数，确保 6 个 epoch 内能够充分调整）；
  - **`weight_decay = 0.0`**（防止权重衰减将 $\theta_l$ 拉向 `0`，从而把 $g_l$ 人为拉向区间中点 `0.275`）。

### 3. 训练期监控指标
每个 epoch 结束时，在训练日志中记录并打印 12 层当前门控值 $g_0, g_1, \dots, g_{11}$，用于观察浅层、中层、深层视觉比例在训练过程中的动态演化趋势。

---

## 四、 对照基线与评测方案

### 1. 对照基线
- **B0（训练基线）**：`RAD-DINO CrossLR-5x`（无门控；`test` Beam=3：`BLEU_4=0.1099`, `ROUGE_L=0.2711`, `CE_F1=0.5102`, `Laterality F1=0.6711`）
- **B1（免训练上限参照）**：`B0 + 推理期后 4 层 α=2.0`（`test` Beam=3：`BLEU_4=0.1139`, `ROUGE_L=0.2765`, `CE_F1=0.5164`, `Laterality F1=0.6879`）

### 2. 端到端评测（`val` 737 例 + `test` 2,058 例，Beam=3）
- **NLG 指标**：`BLEU_1..4`、`METEOR`、`ROUGE_L`
- **临床指标**：`CheXbert` `ce_precision`、`ce_recall`、`ce_f1`
- **空间侧别指标**：`Laterality micro F1` 及 `left / right / bilateral` 逐类 P/R/F1（检验不依赖 Prompt 的纯视觉空间信息是否增强）

### 3. 白盒因果体检（`val` 737 例）
复用 [eval_prompt_cross_attn_depth.py](../../scripts/eval_prompt_cross_attn_depth.py) 对最佳 checkpoint 做三项白盒核验：
1. **门控分布检查**：记录最终学到的 $g_0 \sim g_{11}$，对比浅/中/深层的权重分配；
2. **反事实换图敏感度（`exp2`）**：核查 `delta_cross_swap_l2` 与 `h_swap_l2`，排查模型是否通过向 `LN_no-affine(ΔCross)` 输出与图像无关的“常数偏置向量”来规避门控约束；
3. **分层因果 NLL 扫描（`exp3`）**：重点检查 `swap_early_0_3` 与 `swap_mid_4_7` 是否从基线的接近 0 变化转为明显的 NLL 惩罚，以及 `laterality` 侧别词的真假图 NLL 降幅是否超过基线 `RAD-DINO CrossLR-5x` 的 `-0.1587`。

---

## 五、 结果判读与后续迭代路径

| 观测结果 | 结论解释 | 后续迭代方向 |
| :--- | :--- | :--- |
| `test` 指标超过 `B1`（`CE_F1 > 0.5164`、`Lat_F1 > 0.6879`），且 `exp3` 中 0–7 层出现明显因果 NLL 贡献 | 全 12 层归一化门控有效唤醒了浅中层视觉融合，且未破坏预训练语言主干 | 直接确立为新基线；可按需做 `v1.1`（仅后 4 层消融）验证全层收益 |
| `test` 指标未超 `B1`（或持平 `B0`），同时 $g_0 \sim g_7$ 停留在下界 `0.05` 或浅层噪声干扰主干 | 浅层保留纯 BERT 语言建模更稳，视觉门控只适合加在决策层 | 启动 **`v1.1` 消融**：仅在后 4 层（8–11 层）加归一化门控（$g_l \in [0.10, 0.50]$，初值 `0.15`），前 8 层恢复原生结构 |
| $g_l$ 数值明显升高，但 `CE_F1` 无提升、且 `exp2` 换图敏感度未随之上升 | 模型通过输出与图像无关的固定方向向量绕过了归一化门控约束（常数偏置作弊） | 启动 **`v2` 升级**：在归一化门控基础上叠加**反事实换图 Margin Loss**（真图 vs 批内错位假图，强制拉大 `laterality / disease` 词的 NLL 间隔） |

---

## 六、 实验结果与弃用结论（2026-12-16）

- **实验状态**：**已弃用（`fail`）**
- **6-epoch 端到端实测（`test`，Beam=3）**：
  - `CE_F1 = 0.5170`（vs `cross_lr5x` 基线 `0.5102`、`alpha=2.0` 放大上限 `0.5164`）；
  - `Laterality micro F1 = 0.6604`（较基线 `0.6711` 下降 `-0.0107`），其中 `bilateral F1 = 0.3394`（较基线 `0.4037` 大幅下跌 `-0.0643`）；
  - `BLEU_4 = 0.1110`，`ROUGE_L = 0.2725`。
- **白盒因果诊断（`val` `exp2 / exp3`）**：
  - **浅中层未被唤醒**：`swap_early_0_3` 与 `swap_mid_4_7` 的全部正文 `ΔNLL` 仍仅 `+0.0018 / +0.0026`，与无门控基线（`+0.0024 / +0.0019`）几乎无差；
  - **确认存在常数偏置作弊**：深层 `L11` 的正文换图特征变化 `body delta_cross_swap_rel_l2` 从基线 `0.820` 降至 **`0.590`**、`body h_swap_rel_l2` 从 `0.262` 降至 **`0.217`**，说明模型确实向归一化后的视觉残差输出了与图像无关的固定方向偏置。
- **叠加反事实 Margin Loss 对照后的弃用判断**：
  - 在 2-epoch 探针续训对比中，`cross_norm_gate_v1 + cf_margin`（`CE_F1 = 0.5214`，`Lat_F1 = 0.6782`）相比**零新增参数、零结构改动**的原生 `cross_lr5x + cf_margin`（`CE_F1 = 0.5202`，`Lat_F1 = 0.6757`）仅有 `+0.0012 / +0.0025` 的微弱差异，且中层 `swap_mid_4_7` 唤醒幅度反而更弱（`laterality ΔNLL`: `+0.0439` vs `+0.0850`）。
  - 由此确认：**几乎全部正向收益均来自反事实换图 Margin Loss，而非 `cross_norm_gate_v1` 结构本身**。该方案不再继续投入训练算力，仅作为“纯结构强行放大残差会被常数偏置绕过、必须依赖因果 Loss 约束”的诊断证据归档。
