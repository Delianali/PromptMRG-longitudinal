# Decoder v2 实验设计：PromptMRG + Rad-DINO + 稀疏门控跨模态注意力

## 1. 实验基本信息与基线锚点

| 项目 | 设计方案 |
| :--- | :--- |
| **实验版本** | Decoder v2 — `PromptMRG + Rad-DINO + cross_lr5x + Sparse Gated Cross-Attention` |
| **直接基线** | Decoder v1（`PromptMRG + Rad-DINO + cross_lr5x`） |
| **分阶段策略** | **Phase 1**：不绑定 Disease Query（DQ），保持与 v1 严格控制变量；<br>**Phase 2**：待 Phase 1 验证稀疏门控有效后，再与上游松耦合 `dq_e1_native_cls` 组合（避免早期 DQ attention bias / prefix 强耦合导致的指标回退）。 |
| **训练与优化锚点** | 延续 v1 配置：`cross_attn_lr_mult = 5.0`（`init_lr=5e-5`，cross-attention 与新增门控/温度参数峰值 lr 为 `2.5e-4`），`warmup_steps=2000`，`max_grad_norm=1.0`，6 epochs；对 1D 门控偏置 $b_g$ 与温度标量 $\tau_h$ 禁用 `weight_decay`（设为 `0.0`）。 |
| **代码落点** | `models/med.py`（`BertSelfAttention` 与 `BertSelfOutput`）、`models/blip.py`、`main_train.py`（参数组与配置解析） |

---

## 2. 实验动机与核心假设

结合 Decoder v1（[decoder_v1_cross_lr5x.md](./decoder_v1_cross_lr5x.md)）的探针结论，当前 `Rad-DINO + BERT Decoder` 在跨模态交互阶段存在两个正交瓶颈：

1. **空间注意力严重过平（背景稀释）**  
   196 个 Rad-DINO patch 上的归一化注意力熵 `cross_entropy_norm` 高达 `0.976–0.983`，`top-10` 权重之和仅 `11.7%–13.2%`，局部病灶、导管尖端及左右侧别特征被大面积背景 patch 稀释。
   - **假设 H1（空间稀疏）**：将 cross-attention 由全稠密 Softmax 改为稀疏注意力，能够将低相关背景 patch 权重压零，显著降低 `cross_entropy_norm`，从而直接提升细粒度临床指标（CE-F1）与解剖侧别准确率（Laterality F1）。
2. **跨模态残差写入偏弱且不分 token 角色**  
   v1 在推理期对 8–11 层暴力缩放 `alpha=2.0` 即可带来 NLG、CE-F1（`+0.0062`）与 Laterality F1（`+0.0168`）的全线提升；但固定放大对纯语法/模板词（如 `"the"`, `"as compared to"`）也会强制注入视觉噪声。
   - **假设 H2（自适应门控）**：在跨模态残差写入处引入上限为 `2.0`、初值为 `1.0` 的可学习门控，使模型能够按 token 与 head 动态调节写入强度——对病灶、侧别、导管等视觉实词主动放大（趋近 `2.0`），对纯语言虚词自动抑制（趋近 `0`），在超越固定 `alpha=2.0` 临床收益的同时保留更优的语言流畅度。

---

## 3. 模型结构设计

### 3.1 模块 A：空间稀疏跨模态注意力（`models/med.py` → `BertSelfAttention`）

仅作用于 `is_cross_attention == True` 分支（self-attention 保持标准 Softmax 不变）：

- **首选方案 A1：`1.5-Entmax` + 可学习 Per-Head 温度 $\tau_h$**
  - 计算方式：
    $$\alpha = \text{Entmax}_{1.5}\!\left(\frac{S}{\tau_h}\right), \quad \tau_h = \exp(\log \tau_h)$$
    其中 $S$ 为缩放点积后的 attention logits（尺寸 $B \times H \times L_{\text{txt}} \times N_{\text{vis}}$），$\log \tau_h \in \mathbb{R}^H$ 初始化为 `0.0`（即 $\tau_h = 1.0$），且 `weight_decay = 0.0`。
  - **选型理由**：
    1. **自适应稀疏度**：完全可微且无需固定超参 $k$，能同时兼容胸片中的**极局部征象**（气胸边缘、小结节、导管尖端，仅聚焦少数 patch）与**弥漫/双侧征象**（肺水肿、心影增大、双侧胸腔积液，保留较宽区域）；
    2. **精确压零**：不同于低温 Softmax 仍保留长尾噪声，`1.5-Entmax` 可直接将无关背景 patch 权重压为精确 `0`；
    3. **实现轻量**：纯 PyTorch 约十余行闭式求解即可实现，无额外外部依赖。

- **备选方案 A2：`Top-k` 截断 + 全局锚点保底（作为消融对照备用）**
  - 仅保留每个 query 行得分最高的 $k$ 个 patch（如 $k \in \{16, 24, 32\}$），其余置 $-\infty$ 后做 Softmax。
  - **关键约束**：必须将 Rad-DINO 的 `[CLS]`（或全局池化 token）拼入 key/value 序列并设为**永不被 mask 的全局锚点**，同时训练第 1 个 epoch 采用全量 Softmax 或退火 $k$（如 `64 → 24`），防止早期对齐阶段梯度断流与弥漫征象掉点。

### 3.2 模块 B：Token / Head 自适应残差门控（`models/med.py` → `BertSelfOutput` / `BertAttention`）

在 cross-attention 残差写入处引入条件门控：

$$h_{\text{out}} = \text{LayerNorm}\Big(h + g(h, c) \odot \text{Dropout}\big(W_o c\big)\Big)$$

其中 $h \in \mathbb{R}^{B \times L \times d}$ 为 self-attention 后的文本隐状态，$c \in \mathbb{R}^{B \times L \times d}$ 为稀疏 cross-attention 聚合出的多头视觉上下文向量（拼接后，$W_o$ 前）。

- **门控函数与关键初始化**：
  $$g(h, c) = s \cdot \sigma\big(W_g [h; c] + b_g\big), \quad s = 2.0$$
  - **初值严格锚定在 `1.0`**：$W_g$ 采用极小方差或零初始化、$b_g = 0$，使训练起点 $g_{\text{init}} = 2.0 \cdot \sigma(0) = 1.0$，与标准残差连接严格等价；
  - **禁止 0 初始化**：BERT 解码器语言先验极强，类似 Flamingo 的 `tanh(0)=0` 初始化会诱导模型直接跳过视觉支路；
  - **上限设为 `2.0`**：赋予模型将关键视觉 token 的残差写入动态放大至 v1 探针验证有效的 `alpha = 2.0` 量级的能力。
- **门控粒度选择**：
  - **首选 Head-wise（每层 $H = 12$ 维）**：在 `W_o` 投影之前按 attention head 分别调制 `context_layer`，参数量极小（每层仅 `2*768 → 12`）、训练稳健、不易过拟合，且便于后续按 head 做可解释性分析；
  - **进阶可选 Channel-wise（768 维）**：若 Head-wise 表现饱和，可进一步在 `W_o c` 之后尝试 `768` 维通道门控。
- **门控输入选择**：使用 `[h; c]` 联合输入（post-gate），同时感知“当前生成词是否需要视觉信息”以及“本次 cross-attention 读到的视觉特征是否清晰有效”。

### 3.3 防坑与工程约束

1. **不对门控 $g$ 施加趋零 $L_1$ 稀疏正则**：空间去噪完全交由 `1.5-Entmax` 承担，门控 $g$ 仅由语言建模与下游任务损失驱动，防止被正则压塌缩至 0；需对 $b_g$ 与 $\log \tau_h$ 禁用 `weight_decay`。
2. **层级放置**：默认全 12 层全部启用（尝试激活 v1 中休眠的 `mid_4_7` 层），后续可追加消融对比“仅高层 `6–11` 或 `8–11` 启用”。
3. **向后兼容**：通过配置开关控制（如 `cross_attn_sparse_type`、`cross_attn_gate_type`），关闭时严格退化为 v1 行为。

---

## 4. 消融实验设计矩阵

所有实验均基于与 v1 相同的 MIMIC-CXR `longitudinal` 数据划分、Rad-DINO 518 视觉特征及 `cross_attn_lr_mult=5.0` 训练策略：

| 实验编号 | 空间注意力机制 | 跨模态残差门控 | Disease Query | 验证目的 |
| :--- | :--- | :--- | :---: | :--- |
| **Baseline (v1)** | 标准 Softmax | 无（等效 $g \equiv 1$） | 无 | v1 基线（及推理期 `alpha=2.0` 上限参考） |
| **Exp v2-A（纯门控）** | 标准 Softmax | Head-wise $2\sigma(W_g[h;c]+b_g)$，init=1.0 | 无 | 验证动态自适应门控能否**超越**推理期固定 `alpha=2.0` |
| **Exp v2-B（纯稀疏）** | `1.5-Entmax` + 可学习 $\tau_h$ | 无 | 无 | 单独验证降低 `cross_entropy_norm` 对 CE-F1 / Laterality 的增益 |
| **Exp v2-C（稀疏+门控）** | `1.5-Entmax` + 可学习 $\tau_h$ | Head-wise $2\sigma(W_g[h;c]+b_g)$，init=1.0 | 无 | **v2 主方案**：验证空间聚焦与自适应写入的协同增益 |
| **Phase 2（待定）** | 继承 Phase 1 最优结构 | 继承 Phase 1 最优结构 | 上游 `dq_e1_native_cls`（松耦合） | 组合“上游精准定病种（What）+ 下游稀疏门控定位描述（Where/How）” |

---

## 5. 评估指标与机制诊断计划

1. **主任务指标（Val & Test）**
   - **NLG 指标**：`BLEU_1`、`BLEU_2`、`BLEU_3`、`BLEU_4`、`METEOR`、`ROUGE_L`
   - **临床准确率（CE）**：`ce_precision`、`ce_recall`、`ce_f1`
   - **侧别准确率（Laterality）**：`lat_micro_precision`、`lat_micro_recall`、`lat_micro_f1`，以及 `left` / `right` / `bilateral` 各自 Precision / Recall / F1
2. **机制诊断与训练监控指标**
   - **空间稀疏度**：各层（`early_0_3` / `mid_4_7` / `late_8_11`）`cross_entropy_norm`、`cross_top1`、`cross_top5`、`cross_top10` 及非零视觉 token 比例
   - **写入动态**：`cross_over_h_ratio`、各层门控均值 `mean(g)` 与标准差 `std(g)`（监控是否出现全塌缩到 0 或全饱和到 2 的异常）
   - **Token 分化验证**：统计 **视觉实词**（侧别词、病灶名词、解剖部位、导管/支持装置）与 **功能虚词**（冠词、介词、模板连接词）上的平均门控值 $g$ 差异，验证模型是否真正学会“按需看图”。

---

## 6. 实验结果与分析

> 日志路径：`results/promptmrg_rad_dino_decoder_v2_2026-12-15/longitudinal.log`（[longitudinal.best.json](file:///data4/chm/PromptMRG/results/promptmrg_rad_dino_decoder_v2_2026-12-15/longitudinal.best.json)），最佳轮次均为 Epoch 5（依据 `val_ce_f1`）。

### 6.1 Validation 集对比（Best w.r.t `val_ce_f1`，Epoch 5，N = 737）

| 实验 | `train_loss` | `val_BLEU_1` | `val_BLEU_2` | `val_BLEU_3` | `val_BLEU_4` | `val_METEOR` | `val_ROUGE_L` | `val_ce_precision` | `val_ce_recall` | `val_ce_f1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 (`cross_lr5x`)** | **4.6362** | **0.3708** | **0.2297** | **0.1525** | 0.1062 | 0.1655 | 0.2757 | 0.4924 | 0.5174 | 0.4797 |
| **Exp v2-C（稀疏+门控）** | 4.6428 | 0.3699 | 0.2291 | 0.1523 | **0.1064** | **0.1660** | **0.2791** | **0.5055** | **0.5297** | **0.4905** |
| **差值 (`v2-C - v1`)** | +0.0066 | -0.0010 | -0.0005 | -0.0003 | +0.0002 | +0.0005 | **+0.0034** | **+0.0132** | **+0.0123** | **+0.0108** |

### 6.2 Test 集主指标汇总（Epoch 5，N = 2,058）

| 实验 | `BLEU_1` | `BLEU_2` | `BLEU_3` | `BLEU_4` | `METEOR` | `ROUGE_L` | `CE_P` | `CE_R` | `CE_F1` | `Lat_micro_F1` | `bilateral_F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 (`cross_lr5x`, Ep5)** | 0.3990 | 0.2419 | 0.1583 | 0.1104 | 0.1597 | 0.2714 | 0.5278 | 0.5525 | 0.5092 | 0.6711* | 0.4037* |
| **v1 (`alpha=2.0` 探针)** | 0.4071 | 0.2483 | 0.1632 | 0.1139 | 0.1620 | 0.2765 | 0.5332 | 0.5619 | 0.5164 | 0.6879 | 0.4604 |
| **Exp v2-A（纯门控）** | - | - | - | - | - | - | - | - | - | - | - |
| **Exp v2-B（纯稀疏）** | - | - | - | - | - | - | - | - | - | - | - |
| **Exp v2-C（稀疏+门控）** | 0.3965 | 0.2400 | 0.1571 | 0.1095 | **0.1602** | 0.2714 | 0.5274 | **0.5540** | **0.5103** | 待测 | 待测 |

*\*注：v1 的 Laterality 指标来自 `analysis_inference_visual_probe_test_beam3_2026-12-15/summary.json`（基于 `model_best.pth` 的 `beam3_alpha_1.0` 推理评测）；Exp v2-C 的 Epoch 6 末轮 Test 指标为 `BLEU_4=0.1088, ROUGE_L=0.2706, CE_F1=0.5049`（Val `CE_F1=0.4865`）。*

### 6.3 权重与机制初步观察（基于 `model_best.pth`）

1. **可学习温度 $\tau_h = \exp(\log \tau_h)$ 随层深递增**：Layer 0–4 均值为 `1.096–1.124`，Layer 5–7 为 `1.151–1.211`，Layer 8–11 显著升高至 `1.331 / 1.396 / 1.578 / 1.658`（最高 head 达 `2.212`）。说明高层解码时 `1.5-Entmax` 原生锐度偏高，模型主动放大温度以保留更宽的视觉上下文带宽。
2. **残差门控未发生塌缩**：各层 `2*sigmoid(bias)` 稳定在 `0.975–0.984`，门控权重范数 `||W_g||_F` 位于 `2.89–3.31`（未退化为恒等映射，也未塌缩至 0）。
3. **客观对比结论**：
   - 在验证集上，Exp v2-C 相比 v1 取得全面且显著的临床指标提升（`val_ce_f1` `+1.08` 点，`val_ROUGE_L` `+0.34` 点）。
   - 在测试集上，`test_ce_f1`（`0.5092 → 0.5103`）与 `test_METEOR`（`0.1597 → 0.1602`）小幅优于 v1 Ep5，但 `BLEU_1~4` 略降（`BLEU_4: 0.1104 → 0.1095`），且尚未追平 v1 高层缩放 `alpha=2.0` 探针（`test_ce_f1=0.5164`）。
   - 结合高层温度自发上升的现象，下一步最值得排查两件事：① 对 `v2-C` 运行 `Laterality` 与 `cross_entropy_norm` / 门控分化探针，确认增益和瓶颈所在；② 跑通消融 **Exp v2-A（Softmax + 纯门控）**，验证是否是因为 `1.5-Entmax` 早期或局部过度截断限制了部分 NLG 与测试集 CE 收益。
