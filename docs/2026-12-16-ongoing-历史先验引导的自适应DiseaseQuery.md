# 2026-12-16 · 历史先验引导的自适应 Disease Query（`Prior-Guided Query Refinement`）

**创新 1 · `ongoing` · 2026-12-17 更新**

**用旧片调整当前 Query，能否比静态 Query 更准确地识别本次病灶？** 纵向 E1 已尝试用历史报告和旧片引导读图，测试集报告 CE-F1 从 **0.5335 降至 0.5303**。原设计中只改变 Query 更新方式的双期对照尚未启动，研究仍在继续。

## 一、已完成的历史图文实验

MIMIC-CXR Longitudinal 包含 92,374 例训练样本、737 例验证样本和 2,058 例测试样本。模型以 PromptMRG + RAD-DINO（518×518）和[单期 DQ-E1](./2026-12-15-succeed-DiseaseQuery替换Prompt预测分支.md)为基础，用 18 个疾病 Query 读取 37×37 个原生图像 Patch。

[纵向 E1](./2026-12-16-plan-纵向DiseaseQuery与Decoder自注意力注入.md) 实现了“先读旧片，再用患者历史调整当前 Query”。模型先从[历史报告的 MedCLIP 句向量](../dataset/longitudinal.py)提取病种信息，再读取旧片得到 $H$，用 $Q_c=Q_0+\alpha W_h H$ 读取当前片。两期共享读图层，$\alpha$ 是初值为 0.02 的可学习标量。[实际配置](../results/promptmrg_rad_dino_long_dq_e1_2026-12-16/longitudinal/disease_query_config.json) · [前向实现](../models/disease_query.py#L648) · [训练日志](../results/promptmrg_rad_dino_long_dq_e1_2026-12-16/longitudinal.log)

以下各组都使用[纵向训练集类别先验](./2026-12-16-succeed-更换当前数据集base_probs实验记录.md) `base_probs_longitudinal.json` 和 CLIP 检索，训练 6 轮，按验证集 CE-F1 选模。除验证集列外，分数均为测试集报告指标（2,058 例，Beam = 3）。

| 实验 | 最佳轮次 | 验证集 CE-F1 | BLEU-4 | METEOR | ROUGE-L | CE-P | CE-R | CE-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [E0 单期 DQ-E1](../results/promptmrg_rad_dino_dq_e1_long_base_probs_tau1.0_2026-12-16/longitudinal.best.json) | 6 | 0.5050 | 0.1128 | 0.1610 | 0.2737 | 0.5493 | 0.5789 | **0.5335** |
| [E1 纵向 DQ，仅硬 Prompt](../results/promptmrg_rad_dino_long_dq_e1_2026-12-16/longitudinal.best.json) | 5 | 0.5118 | 0.1118 | 0.1616 | 0.2726 | 0.5474 | 0.5759 | **0.5303** |
| [E2 纵向 DQ + V](../results/promptmrg_rad_dino_long_dq_e2_2026-12-16/longitudinal.best.json) | 6 | 0.5127 | 0.1099 | 0.1591 | 0.2706 | 0.5496 | 0.5824 | 0.5341 |
| [E3 纵向 DQ + K/V](../results/promptmrg_rad_dino_long_dq_e3_2026-12-16/longitudinal.best.json) | 5 | 0.5153 | 0.1101 | 0.1618 | 0.2724 | 0.5502 | 0.5825 | 0.5340 |

**纵向 E1 与单期 E0 的比较。** 验证集 CE-F1 提高了 0.68 个百分点，测试集却下降了 0.31 个百分点（按原始值计算），精确率和召回率均略降。本轮没有观察到报告 CE-F1 的测试集收益。[E2、E3](./2026-12-16-succeed-纵向DiseaseQuery注入Self-Attention的Key与Value.md) 还改了 Decoder 的 Self-Attention，成绩与 E0 接近，不能把差值归因于 Query 精炼。

**原方案还缺一组对照。** 纵向 E1 没有使用下文的 `context_label` 状态嵌入、逐病种逐维门控、Prior Dropout 或跨期差分分类头。单期 E0 也没有读取旧片。要测精炼本身的增益，需要固定双期输入、融合头和训练设置，仅切换当前 Query 是否接受历史更新，比较 `BiDQ-Static` 与 `BiDQ-Refined`。报告 CE-F1 也不能代替上游 Prompt F1 或病灶对齐评估。

## 二、原始设计与待验证的机制

单期模型对所有患者使用同一组静态 Query。以胸腔积液为例，若上次检查提示右侧积液，模型能否借助旧片的病灶表征，在当前片上核实积液仍在、已经消退或出现变化？两次拍片的体位和吸气程度可能不同，原方案让共享的 Query 分别读取两期图像，在病种层面比较特征。

### 当前状态与变化方向分开建模

对 [RC5 验证标注](../data/mimic_cxr/annotations/rc5_labels/val/findings.jsonl)的前期统计覆盖 917 例、每例 13 个病种。其中 10.7% 的病种槽位有显式纵向表述，3.6% 有方向性变化。该统计使用的标注范围与上表 737 例模型验证集不同。

因此，18 个硬 Prompt 只预测本期的 `[BLA]/[POS]/[NEG]/[UNC]`。好转、稳定和恶化可作为双期特征的辅助监督，由 Decoder 决定是否写出对比。[E4 病种级进展监督](./2026-12-17-ongoing-纵向DiseaseQuery病种级进展监督E4.md)记录了这一方向的后续设计。

### 双期读图与分类

1. **Prior 状态注入与旧片读出（`Prior Readout`）**
   - 输入 Prior 原生 patch $V_p \in \mathbb{R}^{B \times 1369 \times 768}$（与 Current 共享冻结 `RAD-DINO`）与已知的 `context_label`（14 维补 4 维默认 `[BLA]` 成 18 维，经嵌入表映射为 $e_{\text{state}}(y_p) \in \mathbb{R}^{B \times 18 \times d}$）。
   - 构造 Prior Query 起点：$q_p^{(0)} = q_{\text{base}} + e_{\text{state}}(y_p)$。
   - 经过共享的 2 层 `DiseaseQueryLayer` 读出 Prior 视觉表征 $r_p \in \mathbb{R}^{B \times 18 \times d}$。
2. **实例自适应 Query 精炼与新片读出（`Prior-Guided Current Readout`）**
   - 利用旧片病灶表征动态更新 Current Query：
     $$q_c^{(0)} = q_{\text{base}} + g_{\text{ref}} \odot \text{LN}\big(\text{Linear}(r_p)\big)$$
     其中可学习门控向量 $g_{\text{ref}} \in \mathbb{R}^{18 \times d}$ 初始化为 `0.1`，使历史信息在训练初期只占较小权重。
   - 用**同一个共享 `DiseaseQueryLayer`** 带着 $q_c^{(0)}$ 读取 Current 原生 patch $V_c \in \mathbb{R}^{B \times 1369 \times 768}$，得到对齐的当前病灶表征 $r_c \in \mathbb{R}^{B \times 18 \times d}$。
3. **跨期差分融合与共现建模**
   - 构造逐病种跨期融合特征：
     $$u_i = \text{MLP}\big([r_{c, i},\; r_{p, i},\; r_{c, i} - r_{p, i},\; e_{\text{state}}(y_{p, i})]\big) \in \mathbb{R}^{d}$$
   - 再经 1 层病种间 `Self-Attention` 建模跨病种协同变化（如肺水肿与胸腔积液、心影增大同步波动），输出 Current 18 维 Prompt 分类 logits；可选附加 `rc5` 3 分类 Masked 进展辅助头 $\mathcal{L}_{\text{prog}}$（仅作特征监督）。
   - **进阶扩展（完整历史报告文本）**：后续可将 `context_report` 经冻结医学文本编码器（如 BioClinicalBERT）编码为序列特征，让 $q_p^{(0)}$ 对历史报告 token 做一次 Cross-Attention，抽取 `context_label` 之外的严重度/侧别/器械型号信息。

### 如何减少对历史标签的依赖

- **Prior Dropout（训练期 `p = 0.15~0.20`）**：在每个样本（或样本内按随机掩码）以 `15%~20%` 的概率将 $r_p$ 与 $e_{\text{state}}(y_p)$ 全部置零（此时 $q_c^{(0)} = q_{\text{base}}$），防止模型偷懒直接照抄 `context_label`，强迫其真正借助 $r_c$ 与 $r_c - r_p$ 判别新发或已吸收病灶，同时天然兼容无历史检查样本。
- **输入范围**　`context_image`、`context_label`、`context_report` 在纵向评测设定下均为推理期天然可用的历史输入，不接触任何 Current 标签。

## 三、待做的对照实验

两组共用历史图像、`context_label` 状态嵌入、差分融合头、Prior Dropout（0.15）及相同的训练设置。两组之间只改变读当前片前的 Query。

| 原阶段 | 实验 | 读取当前片的 Query | 对照与目的 |
| --- | --- | --- | --- |
| Step 2a | `BiDQ-Static` | 固定的 $q_{\text{base}}$ | 与单期 E0 比较，评估引入双期输入与融合的整体收益 |
| Step 2b | `BiDQ-Refined` | 由旧片表征更新的 $q_c^{(0)}$ | 与 BiDQ-Static 比较，估计精炼本身的增益 |

- **上游分类**　比较前 14 个病种的 Example-P/R/F1、Micro-F1 和 Macro-F1，单列历史阴性转阳性、阳性转阴性的病例。
- **报告生成**　固定 Beam = 3，比较 BLEU-1 至 BLEU-4、METEOR、ROUGE-L 和 CE-P/R/F1。
- **机制检查**　另做 Prior Dropout 开关对照，检查历史与当前标签相反时的纠错率。可视化同一病种的双期注意力，辅助判断病灶是否对齐。

## 四、原双记忆方案的后续设想

原方案（`Dual-Memory Bi-DQ`）还计划将跨期特征 $u_i$ 与[创新 4 的 kNN 先验](./2026-12-16-failed-RAD-DINO逐病种kNN软标签先验v1.md) $e_{\text{knn},i}$ 拼接后分类，可选叠加逐病种 Logit 残差。目的是在旧片正常或缺少历史时，检验相似病例能否帮助识别新发病灶。

**Step 3（`BiDQ-DualMem`）尚未验证。** 单期 kNN v1 使用原始 `base_probs.json`，纵向 E0–E3 使用 `base_probs_longitudinal.json`。若继续联合实验，需统一类别先验，分别与单独的 kNN 和 BiDQ-Refined 对照。

原方案还保留了三种可选扩展。可将历史报告直接输入 Decoder，在后四层加入门控纵向支路和方向互换对比损失，或为侧别明确的病种拆分左右 Query 并加入二维位置编码，以检查模型能否分别描述左右侧相反的变化。
