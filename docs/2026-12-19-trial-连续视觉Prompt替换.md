# 基于 B2-10 的连续视觉 Prompt 替换实验（P2、P3、P4，进行中）

B2-10 用离散状态提示疾病是否存在。两份报告中的胸腔积液都可能对应 `[POS]`，但积液的侧别和程度可能不同。这组实验检验直接把当前影像的疾病特征交给 Decoder，能否保留更多描述细节，同时维持临床准确性。

| 实验 | GPU | Query 数 | Decoder 的疾病提示 | DQ 分类监督 |
|---|---:|---:|---|---|
| [B2-10 基线](../results/promptmrg_rad_dino_b2_ep10_2026-12-17/longitudinal.best.json) | — | 18 | 硬状态，训练用标签，推理用预测 | 原始四分类 |
| [P2 · Visual Prompt](../results/promptmrg_rad_dino_b2_p2_ep10_2026-12-19/longitudinal.log) | 1 | 18 | 连续视觉特征 | 原始四分类 |
| [P3 · Hybrid Prompt](../results/promptmrg_rad_dino_b2_p3_ep10_2026-12-19/longitudinal.log) | 2 | 18 | 连续视觉特征加状态概率加权的词向量 | 原始四分类 |
| [P4 · RC5 Visual Prompt](../results/promptmrg_rad_dino_b2_p4_ep10_2026-12-19/longitudinal.log) | 3 | 13 | 连续视觉特征 | 仅 RC5 的 13 个病种二分类 |

## 三组分别验证什么

- **P2 对 B2-10**。将当前原生 patch 读取后的 DQ 特征从 512 维投影至 768 维，加入疾病身份嵌入，直接替换硬 Prompt。特征取自全局残差和 CLIP 检索融合之前。训练和推理都不喂真实疾病状态，因此比较也包含取消训练时真实提示的影响。
- **P3 对 P2**。用未经先验调整的四分类预测概率加权四个状态词向量，再与 P2 的提示逐位置相加。只增加这一项，检验显式状态概率是否有帮助。
- **P4 对 P2**。只创建 13 个 Query，去掉 No Finding 和四个辅助位置。按 study_id 对齐 RC5 的 findings.jsonl，只对明确的 1 和 0 计算二分类损失。跳过无效、排除、缺失、不确定和阴阳冲突标签。无有效标签的样本仍参与报告生成。关闭原四分类及其先验调整。此对照同时改变监督来源、类别数和 Query 数，不能单独归因于标签质量。

## 共同设置

三组均按 B2-10 的单期架构从相同的预训练组件重新训练，不加载已训练的 B2 或 E3 权重。保留 Longitudinal-MIMIC 的数据划分和 CLIP 检索设置。只用当前影像，不读取历史影像或历史报告，也不向 Self-Attention 注入纵向 K/V。这样可以单独观察连续提示在单期模型中的表现。日志名中的 `longitudinal` 表示所用数据划分。

冻结 RAD-DINO，保留 196 个 Cross-Attention 图像位置。送入提示投影的 DQ 特征和 P3 的预测概率均保持 detach。生成损失训练提示投影和解码器，分类损失训练 DQ。三组均使用 WordPiece、10 轮、batch 18、种子 456789、分类权重 4、beam 3、最多新增 150 个 token。三组均保持 `min_length=100`。扣除起始符和疾病提示，P2/P3 的正文下限为 81，P4 为 86。比较 P4 与 P2 时也要考虑这 5 个 token 的差异。

按验证集 CE-F1 选轮，比较同轮测试集 CE-F1、BLEU-4、METEOR 和 ROUGE-L。报告评测均沿用 14 标签 CheXbert，P4 的 13 个 Query 同时提供视觉提示和分类特征，RC5 标签仅用于分类监督。每组日志同目录保存配置、最佳权重和训练结束后的 `longitudinal.best.json`。

## 已停止的 E3 试跑

2026-12-19 切换至 B2-10 前，三组 E3 实验均在第 1 轮手动停止。日志末尾的 SIGTERM 来自本次切换。以下为最后记录的训练步数，不计入正式结果。

| 旧实验日志 | 最后记录步数 |
|---|---:|
| [E3-P2](../results/promptmrg_rad_dino_p2_ep10_2026-12-19/longitudinal.log) | 610 / 5131 |
| [E3-P3](../results/promptmrg_rad_dino_p3_ep10_2026-12-19/longitudinal.log) | 620 / 5131 |
| [E3-P4](../results/promptmrg_rad_dino_p4_ep10_2026-12-19/longitudinal.log) | 610 / 5131 |
