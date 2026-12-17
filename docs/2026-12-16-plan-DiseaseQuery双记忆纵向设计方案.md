# 2026-12-16 · Disease Query 双记忆纵向设计方案（`Dual-Memory Bi-DQ`）

- **底座**：`PromptMRG + RAD-DINO (518×518)` + `DQ-E1`（单期基线：Prompt `Example-F1 = 0.5579`，报告 `CE-F1 = 0.5335`）
- **数据集**：MIMIC-CXR Longitudinal（Train `92,374` / Val `737` / Test `2,058`，均含 `context_image`、`context_report`、`context_label` 与 `rc5_labels`）

## Step 1 实验结果（2026-12-17）

**DQ-kNN v1 判定为 `failed`，双记忆方案保留 `plan`。** 本次只测试了单期模型的群体检索记忆。个体历史记忆（BiDQ-Static、BiDQ-Refined）和两种记忆联合使用的效果（BiDQ-DualMem）尚未验证。

[DQ-kNN v1](../configs/rad_dino_dq_knn_v1.json) 用 RAD-DINO 检索 21 个相似病例，按病种汇总标签，替换原来的 CLIP 检索特征。加入这些信息后，报告的疾病判断精确率和召回率都下降了，CE-F1 从 **0.5335 降到 0.5050**，下降约 **2.86 个百分点**。文本指标也全部下降。

两组均训练 6 轮，按验证集 CE-F1 选取最佳轮次。下表为该轮在 MIMIC-CXR Longitudinal 测试集上的结果（2,058 例，Beam = 3）。差值用未舍入的原始分数计算。

| 指标 | [DQ-E1 基线](../results/promptmrg_rad_dino_dq_ablation_2026-12-15/rad_dino_dq_e1_native_cls_longitudinal.best.json) | [DQ-kNN v1](../results/promptmrg_rad_dino_dq_knn_v1_2026-12-16/longitudinal.best.json) | 相对基线的差值 |
| --- | ---: | ---: | ---: |
| 最佳轮次 | 6 | 2 | — |
| BLEU-1 | 0.3973 | 0.3925 | −0.0048 |
| BLEU-2 | 0.2400 | 0.2363 | −0.0036 |
| BLEU-3 | 0.1572 | 0.1539 | −0.0033 |
| **BLEU-4** | 0.1103 | **0.1067** | **−0.0036** |
| METEOR | 0.1599 | 0.1519 | −0.0080 |
| ROUGE-L | 0.2725 | 0.2684 | −0.0042 |
| CE-P（精确率） | 0.5473 | 0.5223 | −0.0250 |
| CE-R（召回率） | 0.5829 | 0.5486 | −0.0343 |
| **CE-F1** | 0.5335 | **0.5050** | **−0.0286** |

[训练日志](../results/promptmrg_rad_dino_dq_knn_v1_2026-12-16/longitudinal.log)中，第 2 轮的验证集 CE-F1 最高，为 0.4859。本次同时启用了特征拼接和 Logit 残差，尚无仅做特征拼接的对照，因此无法单独判断哪一步造成了下降。上游 Prompt F1 和各尾部病种的表现仍需单独评估。

---

## 一、 总体定位与核心故事（Dual-Memory Disease Query）

单期 `DQ-E1`（[2026-12-15-succeed-DiseaseQuery替换Prompt预测分支.md](./2026-12-15-succeed-DiseaseQuery替换Prompt预测分支.md)）已证明：**用 18 个 Disease Query 从 RAD-DINO 原生高分辨率 patch（`37×37`）聚合特征并替换上游 Prompt 分类分支，能最干净地转化为报告 `CE-F1` 提升（`0.5090 → 0.5335`）**；而上游 Prompt 端 `Example-F1` 每涨 1 个点，下游 `CE-F1` 约稳定兑现 `0.7` 个点。

当前 `DQ-E1` 的剩余短板非常明确：
1. **缺少患者历史先验**：高频病种普遍“高召回、低精度”，正常片无法判断写 `[BLA]` 还是 `[NEG]`，慢性/持续病灶（`cardiomegaly`、`support devices`、`fracture`、`pleural other`）缺乏跨期参照；
2. **弱通用检索先验**：目前依赖通用 `CLIP` 检索的单一 512 维全局文本向量，18 个病种共用同一个向量，对 `lung lesion`、`consolidation`、`fracture` 等尾部病种帮助极弱；
3. **个体历史无法覆盖新发病灶**：旧片原本正常、新片新发气胸或肺部实变时，需要依赖群体相似病例先验兜底。

为此，本方案提出 **双记忆疾病查询（Dual-Memory Disease Query）**，将两个正交记忆统一到上游 Disease Query 空间形成闭环：
- **个体纵向记忆（创新 1：Prior-Guided Query Refinement）**：负责**旧病延续、跨期视觉配准与演变核验**；
- **群体检索记忆（创新 4：无泄露 RAD-DINO kNN 逐病种先验）**：负责**新发病灶识别与尾部罕见病校准**。

### 关键设计原则：解耦「临床事实」与「写作显著性」
前期统计 [rc5_labels/val/findings.jsonl](../data/mimic_cxr/annotations/rc5_labels/val/findings.jsonl)（`917` 例 × `13` 病种）显示，仅 `10.7%` 的病种槽位有显式纵向表述（方向性变化仅 `3.6%`，其余 `89.3%` 为 `none`），且**客观状态变化 ≠ 报告一定写对比**。因此：
- **前端硬 Prompt 只输出 Current 18 维（`[BLA]/[POS]/[NEG]/[UNC]`）**：Prompt 天生编码了“当前报告写不写、阴性还是阳性”，绝不硬塞 `[IMP]/[STB]/[WOR]` 离散进展指令，避免强迫 BERT Decoder 在不该写对比的地方生成幻觉；
- **进展监督留在表征层**：用 `rc5_labels` 构造 Masked 进展辅助头 $\mathcal{L}_{\text{prog}}$ 雕琢双期差分特征；
- **纵向表达与“写不写对比”交给后续 Decoder 阶段**：通过引入 `context_report` 历史报告上下文来补齐 `BLEU-4 / ROUGE-L` 差距。

---

## 二、 创新 1：历史先验引导的实例自适应 Query（`Prior-Guided Query Refinement`）

### 1. 动机
`DQ-E1` 对所有患者使用同一组静态 `query_embed`。而在真实临床复查中，放射科医生先阅读既往报告和既往胸片（得知“上次右胸腔积液、左肺尖气胸”），再带着**患者专属的目标先验**去新片中核对同一病灶。直接对两期图像做空间 patch 像素相减会受吸气深度、体位旋转影响；通过共享 Query 在原生 patch 上先看旧片、再精炼 Query 读新片，可在语义-解剖槽位上完成隐式配准。

### 2. 前向数据流
1. **Prior 状态注入与旧片读出（`Prior Readout`）**
   - 输入 Prior 原生 patch $V_p \in \mathbb{R}^{B \times 1369 \times 768}$（与 Current 共享冻结 `RAD-DINO`）与已知的 `context_label`（14 维补 4 维默认 `[BLA]` 成 18 维，经嵌入表映射为 $e_{\text{state}}(y_p) \in \mathbb{R}^{B \times 18 \times d}$）。
   - 构造 Prior Query 起点：$q_p^{(0)} = q_{\text{base}} + e_{\text{state}}(y_p)$。
   - 经过共享的 2 层 `DiseaseQueryLayer` 读出 Prior 视觉表征 $r_p \in \mathbb{R}^{B \times 18 \times d}$。
2. **实例自适应 Query 精炼与新片读出（`Prior-Guided Current Readout`）**
   - 利用旧片病灶表征动态更新 Current Query：
     $$q_c^{(0)} = q_{\text{base}} + g_{\text{ref}} \odot \text{LN}\big(\text{Linear}(r_p)\big)$$
     其中可学习门控向量 $g_{\text{ref}} \in \mathbb{R}^{18 \times d}$ 初始化为 `0.1`，保证训练初期平滑退化为单期 `DQ-E1`。
   - 用**同一个共享 `DiseaseQueryLayer`** 带着 $q_c^{(0)}$ 读取 Current 原生 patch $V_c \in \mathbb{R}^{B \times 1369 \times 768}$，得到对齐的当前病灶表征 $r_c \in \mathbb{R}^{B \times 18 \times d}$。
3. **跨期差分融合与共现建模**
   - 构造逐病种跨期融合特征：
     $$u_i = \text{MLP}\big([r_{c, i},\; r_{p, i},\; r_{c, i} - r_{p, i},\; e_{\text{state}}(y_{p, i})]\big) \in \mathbb{R}^{d}$$
   - 再经 1 层病种间 `Self-Attention` 建模跨病种协同变化（如肺水肿与胸腔积液、心影增大同步波动），输出 Current 18 维 Prompt 分类 logits；可选附加 `rc5` 3 分类 Masked 进展辅助头 $\mathcal{L}_{\text{prog}}$（仅作特征监督）。
   - **进阶扩展（完整历史报告文本）**：后续可将 `context_report` 经冻结医学文本编码器（如 BioClinicalBERT）编码为序列特征，让 $q_p^{(0)}$ 对历史报告 token 做一次 Cross-Attention，抽取 `context_label` 之外的严重度/侧别/器械型号信息。

### 3. 防盲从与无泄露保证
- **Prior Dropout（训练期 `p = 0.15~0.20`）**：在每个样本（或样本内按随机掩码）以 `15%~20%` 的概率将 $r_p$ 与 $e_{\text{state}}(y_p)$ 全部置零（此时 $q_c^{(0)} = q_{\text{base}}$），防止模型偷懒直接照抄 `context_label`，强迫其真正借助 $r_c$ 与 $r_c - r_p$ 判别新发或已吸收病灶，同时天然兼容无历史检查样本。
- **100% 零泄露**：`context_image`、`context_label`、`context_report` 在纵向评测设定下均为推理期天然可用的历史输入，不接触任何 Current 标签。
- **关键消融与可解释性**：设立 `Static Dual-DQ`（Current 仍用固定 $q_{\text{base}}$ 读图）对比 `Prior-Guided Dual-DQ`（Current 用 $q_c^{(0)}$ 读图），并可视化同一病种 Query 在 Prior 与 Current 图像上的注意力热力图，验证跨期病灶对齐稳定性。

---

## 三、 创新 4：医学领域无泄露 `RAD-DINO` kNN 逐病种软标签先验

### 1. 动机
`DQ-E1` 当前依赖 `CLIP` 文本特征检索，存在两重瓶颈：① `CLIP` 通用表征医学判别力弱；② 21 篇检索报告经 Transformer 压缩成 1 个全局 512 维向量，18 个病种共享同一先验，几乎无法辅助尾部病种。相比之下，利用冻结 `RAD-DINO` 在训练集库内检索视觉最相似病例，直接聚合其真实病种标签分布，可提供**逐病种一对一对齐、无泄露、可解释**的领域先验。

### 2. 离线构建协议（100% 无泄露）
1. **全局特征提取**：使用冻结 `RAD-DINO` 的 `global_pool`（`768` 维，L2 归一化）离线提取 Longitudinal `train (92,374)`、`val (737)`、`test (2,058)` 图像向量。
2. **检索库与隔离规则（固定 `K = 21`，与原 `clip_k = 21` 严格对齐）**：
   - **检索索引库固定为 `train`（`92,374`）**，`val` 与 `test` 绝不互查；
   - **`val / test` 查询**：在 `train` 库中检索余弦相似度最高的 `K = 21` 个病例（注：如 `val/test` 按患者划分与 `train` 无重叠；若存在极端情况可加 `subject_id` 过滤兜底）；
   - **`train` 查询**：在 `train` 库中检索 Top-K 时，**严格过滤掉自身（`id` 相同）以及同一患者（`subject_id` 相同）的所有历史/未来检查**，彻底消除训练集同患者捷径，确保训练与推理分布一致。
3. **温度加权软标签聚合**：
   对每个查询样本，对其 Top-K 邻居的真实 18 维标签（注：`val/test` 原始标注为 14 维，实际只统计有效的前 14 个 CheXpert 病种；后 4 维辅助槽位补均匀/默认分布或仅在前 14 维启用）按相似度计算归一化权重：
   $$w_k = \frac{\exp(\text{sim}_k / \tau_{\text{knn}})}{\sum_{j=1}^{K} \exp(\text{sim}_j / \tau_{\text{knn}})}, \quad \tau_{\text{knn}} = 0.07$$
   得到逐病种 4 分类软标签先验 $P_{\text{knn}} \in \mathbb{R}^{18 \times 4}$ 与样本平均相似度置信度 $s_{\text{mean}} \in \mathbb{R}$。全量文件体积不足 30 MB，可直接常驻内存，替代 1.5 GB 的 `clip_text_features.json`。

### 3. 逐病种融入 `DiseaseQueryHead`
针对第 $i$ 个 Disease Query：
1. **特征级逐病种融合（替代 `global_concat`）**：将 $[P_{\text{knn}, i} \in \mathbb{R}^4,\; s_{\text{mean}} \in \mathbb{R}^1]$ 经轻量 MLP 投影为 $e_{\text{knn}, i} \in \mathbb{R}^{d_{\text{knn}}}$，一对一拼接至第 $i$ 个 Query 的分类特征中。
2. **可学习先验 Logit 残差校准（推荐叠加）**：
   $$\text{logits}_i = \text{logits}_{\text{DQ}, i} + \gamma_i \cdot \log\big(P_{\text{knn}, i} + \epsilon\big)$$
   其中 $\gamma_i$ 为可学习的逐病种非负门控标量（初值 `0.1`），令高频且视觉特征明显的病种由网络自主主导，而 `fracture`、`lung lesion`、`pleural other`、`consolidation` 等低频病种可自动借助相似病例先验完成校准。

---

## 四、 双记忆合流与后续向 Decoder 延伸

1. **双记忆协同（创新 1 + 创新 4）**：
   - 将个体纵向记忆得到的跨期病灶表征 $u_i$ 与群体 kNN 先验 $e_{\text{knn}, i}$ 在第 $i$ 个 Disease Query 槽位合并：
     $$\text{cls\_feat}_i = [u_i,\; e_{\text{knn}, i}] \quad \text{及可选} \quad +\; \gamma_i \cdot \log(P_{\text{knn}, i} + \epsilon)$$
   - 当存在可用历史时，个体记忆主导持续性病灶与变化核验；当历史片正常（新发病灶）或遭遇 Prior Dropout（无历史场景）时，群体 kNN 记忆提供稳定的语义与长尾先验支撑。
2. **与后续 Decoder 扩展的衔接**：
   - 上游双记忆 DQ 稳固拉高 18 维 Prompt 准确率与 `CE-F1` 后，下一步即可在 BERT Decoder 侧单独接入 **`context_report` 历史报告条件输入**（提升 `BLEU-4 / ROUGE-L` 对齐 TIM / BiOTPrompt），并视情况在后 4 层引入**独立门控纵向支路 + 反事实/方向互换对比损失**，进一步攻克侧别归属与纵向变化方向准确率。
   - **可选延展（与原位置+征象 Query 衔接）**：若后续需专门解决“左侧积液减少、右侧积液增多”的左右相反变化混叠，可在双记忆 DQ 框架中对具有明确侧别的病种（胸腔积液、气胸、实变、肺不张、肺阴影、病灶）拆出 `Left / Right` 子 Query 并叠加 2D 空间位置编码。

---

## 五、 分阶段实验矩阵与代码落点

### 1. 递进实验矩阵（严格控制单变量）

| 阶段 | 实验代号 | 实验内容 | 对比基线 | 核心验证问题 |
| :---: | :--- | :--- | :---: | :--- |
| **Step 1** | `DQ-kNN v1`（`failed`） | 用 RAD-DINO kNN 逐病种先验替换 CLIP，v1 同时启用特征拼接和 Logit 残差，单独拼接待验证 | `DQ-E1` (`CE-F1 0.5335`) | 群体检索先验能否改善 Prompt F1 和尾部病种表现 |
| **Step 2a** | `BiDQ-Static` | 双期共享原生 patch DQ + `context_label` 状态嵌入 + Prior Dropout（`0.15`），Current 仍用静态 $q_{\text{base}}$ | `DQ-E1` (`0.5335`) | 引入 Prior 图像与历史状态本身的纵向增益 |
| **Step 2b** | `BiDQ-Refined` | 在 `BiDQ-Static` 上启用 **Prior-Guided Query Refinement**（$q_c^{(0)} = q_{\text{base}} + g_{\text{ref}} \odot \text{LN}(\text{Linear}(r_p))$） | `BiDQ-Static` & `DQ-E1` | 实例自适应 Query 精炼带来的额外准确率与注意力对齐增益 |
| **Step 3** | `BiDQ-DualMem` | **创新 1 + 创新 4 双记忆合流**（`BiDQ-Refined` + `DQ-kNN`） | `Step 1` & `Step 2b` | 个体纵向记忆与群体 kNN 记忆的互补增益 |

Step 1 使用原始 `base_probs.json`，与原始 DQ-E1 对照。后续阶段按[先验对照实验结论](./2026-12-16-succeed-更换当前数据集base_probs实验记录.md)采用 `base_probs_longitudinal.json`，对照组也应使用相同先验。

### 2. 预期代码落点
- **离线 kNN 构建脚本**：`scripts/build_rad_dino_knn_priors.py`（产出 `data/mimic_cxr/rad_dino_knn_k21_longitudinal.npz`，严格按 `subject_id` 隔离 `train` 自检索）。
- **数据加载扩展**：[dataset/medical_dataset.py](../dataset/medical_dataset.py) 支持按开关加载 Prior 图像、`context_label` 及离线 kNN 软标签分布（保持原有单期路径零侵入）。
- **模型模块扩展**：[models/disease_query.py](../models/disease_query.py) 与 [models/blip.py](../models/blip.py) 新增双期共享读出、Prior-Guided Query Refinement、Prior Dropout 与逐病种 kNN 融合接口。

### 3. 评测与诊断指标
- **上游 Prompt 分类指标（Test N = 2,058）**：14 病种 `Example-F1`（`P / R`）、`Micro-F1`、`Macro-F1`，重点盯紧高频误报降幅与尾部病种（`lung lesion`、`consolidation`、`fracture`、`pleural other`）F1 增量；
- **端到端生成指标（Beam = 3）**：`BLEU-1..4`、`METEOR`、`ROUGE-L`、`CE-P`、`CE-R`、`CE-F1`；
- **机制与归因诊断**：对比 Prior Dropout 开启/关闭下对 `context_label` 翻转样本的纠错率（验证“真看图而非盲抄历史”），以及 `BiDQ-Static` vs `BiDQ-Refined` 的双期注意力重叠度可视化。
