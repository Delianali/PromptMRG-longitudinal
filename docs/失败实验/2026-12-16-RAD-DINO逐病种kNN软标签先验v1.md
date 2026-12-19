# 2026-12-16 · RAD-DINO 逐病种 kNN 软标签先验（`DQ-kNN v1`）

**创新 4 · `failed` · 2026-12-17 更新**

**用 RAD-DINO 相似病例的逐病种软标签替换 CLIP 检索后，报告 CE-F1 下降了 2.86 个百分点。** 本次结论适用于同时启用特征拼接和 Logit 残差的单期 v1 配置。

## 一、端到端实验结果

MIMIC-CXR Longitudinal 包含 92,374 例训练样本、737 例验证样本和 2,058 例测试样本。两组均采用 PromptMRG + RAD-DINO（518×518）、[单期 DQ-E1](../成功实验/2026-12-15-单期DQ-E1替换Prompt预测分支.md) 和原始 `base_probs.json`。基线将 21 篇检索报告压缩成一个 512 维向量，供 18 个病种共享。本次实验希望用每个病种各自的标签分布改善长尾病种识别。

[DQ-kNN v1](../../configs/rad_dino_dq_knn_v1.json) 用 RAD-DINO 检索 21 个相似病例，按病种汇总标签，替换原来的 CLIP 检索特征。加入这些信息后，报告的疾病判断精确率和召回率都下降了，CE-F1 从 **0.5335 降到 0.5050**，下降约 **2.86 个百分点**。文本指标也全部下降。

两组均训练 6 轮，按验证集 CE-F1 选取最佳轮次。下表为该轮在 MIMIC-CXR Longitudinal 测试集上的结果（2,058 例，Beam = 3）。差值用未舍入的原始分数计算。

| 指标 | [DQ-E1 基线](../../results/promptmrg_rad_dino_dq_ablation_2026-12-15/rad_dino_dq_e1_native_cls_longitudinal.best.json) | [DQ-kNN v1](../../results/promptmrg_rad_dino_dq_knn_v1_2026-12-16/longitudinal.best.json) | 相对基线的差值 |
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

[训练日志](../../results/promptmrg_rad_dino_dq_knn_v1_2026-12-16/longitudinal.log)中，第 2 轮的验证集 CE-F1 最高，为 0.4859。本次同时启用了特征拼接和 Logit 残差，尚无仅做特征拼接的对照，因此无法单独判断哪一步造成了下降。上游 Prompt F1 和各尾部病种的表现仍需单独评估。

## 二、纯 kNN 的长尾病种诊断

按[纯 kNN 评估方法](../../scripts/build_rad_dino_knn_priors.py#L148)，将[离线先验](../../data/mimic_cxr/rad_dino_knn_k21_longitudinal.npz)与测试标注逐例核对 ID，对前 14 个病种各取概率最大的状态。纯 kNN 的 Example-F1 为 **0.4007**，Micro-F1 为 **0.5048**，Macro-F1 为 **0.2410**。

| 测试集病种 | 标注阳性数 | 纯 kNN 预测阳性数 | 命中阳性数 |
| --- | ---: | ---: | ---: |
| Lung lesion | 117 | 2 | 0 |
| Consolidation | 104 | 3 | 0 |
| Pleural other | 62 | 0 | 0 |
| Fracture | 88 | 2 | 0 |

这四个长尾病种中，直接取最高概率状态几乎从不预测阳性，且没有命中任何阳性病例。该结果只反映检索先验单独做分类时的表现。训练后的 DQ-kNN v1 还使用当前图像和软概率，需另测其逐病种 Prompt F1 才能判断长尾收益。

## 三、检索与融合实现

### 检索库与患者隔离

1. **全局特征提取**：使用冻结 `RAD-DINO` 的 `global_pool`（`768` 维，L2 归一化）离线提取 Longitudinal `train (92,374)`、`val (737)`、`test (2,058)` 图像向量。
2. **检索库与隔离规则（固定 `K = 21`，与原 `clip_k = 21` 严格对齐）**：
   - **检索索引库固定为 `train`（`92,374`）**，`val` 与 `test` 绝不互查；
   - **`val / test` 查询**：在 `train` 库中检索余弦相似度最高的 `K = 21` 个病例，[构建脚本](../../scripts/build_rad_dino_knn_priors.py#L117)对所有划分均排除同一患者；
   - **`train` 查询**：在 `train` 库中检索 Top-K 时，**严格过滤掉自身（`id` 相同）以及同一患者（`subject_id` 相同）的所有历史/未来检查**，彻底消除训练集同患者捷径，确保训练与推理分布一致。
3. **温度加权软标签聚合**：
   对每个查询样本，对其 Top-K 邻居的真实 18 维标签（训练库提供全部 18 维标签，验证和测试时仅评估前 14 个病种）按相似度计算归一化权重：
   $$w_k = \frac{\exp(\text{sim}_k / \tau_{\text{knn}})}{\sum_{j=1}^{K} \exp(\text{sim}_j / \tau_{\text{knn}})}, \quad \tau_{\text{knn}} = 0.07$$
   得到逐病种 4 分类软标签先验 $P_{\text{knn}} \in \mathbb{R}^{18 \times 4}$ 与样本平均相似度置信度 $s_{\text{mean}} \in \mathbb{R}$。实测含样本 ID 的全量 `.npz` 文件约 48.65 MiB，可直接常驻内存，替代 1.5 GB 的 `clip_text_features.json`。

### 先验如何进入 `DiseaseQueryHead`

针对第 $i$ 个 Disease Query：
1. **特征级逐病种融合（替代 `global_concat`）**：将 $[P_{\text{knn}, i} \in \mathbb{R}^4,\; s_{\text{mean}} \in \mathbb{R}^1]$ 经轻量 MLP 投影为 $e_{\text{knn}, i} \in \mathbb{R}^{d_{\text{knn}}}$，一对一拼接至第 $i$ 个 Query 的分类特征中。
2. **可学习先验 Logit 残差校准（v1 已启用，独立贡献待验证）**：
   $$\text{logits}_i = \text{logits}_{\text{DQ}, i} + \gamma_i \cdot \log\big(P_{\text{knn}, i} + \epsilon\big)$$
   其中 $\gamma_i$ 为可学习的逐病种非负门控标量（初值 `0.1`）。

[离线构建脚本](../../scripts/build_rad_dino_knn_priors.py)生成逐病种先验，[分类头](../../models/disease_query.py#L692)使用特征拼接和 Logit 残差。[训练脚本](../../scripts/run_promptmrg_rad_dino_dq_knn.sh)对应单期 DQ-kNN v1。

## 四、结论的适用范围

本次只完成了原双记忆方案的 Step 1。若要判断下降来自哪一步，可在同一类别先验下补做仅拼接特征、关闭 Logit 残差的对照，另报训练后各病种的 Prompt F1。

[创新 1 的历史先验引导 Query](../正在跟进/2026-12-16-纵向DiseaseQuery/2026-12-16-历史先验引导的自适应DiseaseQuery.md) 使用患者自己的历史信息。两种先验联合使用的 `BiDQ-DualMem` 尚无实验结果。
