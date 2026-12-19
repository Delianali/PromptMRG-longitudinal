# 以 B2-10 为基线的 Prompt 后移与报告分词实验

**共同基线为单期 B2-10。** A2 只改变 18 个离散疾病状态进入 Decoder 的位置，T1 和 T2 分别改变正文分词。三组独立训练，第一轮不组合。

## 2026-12-18 启动记录

三组均使用 [B2 启动脚本](../scripts/run_promptmrg_rad_dino_base_probs.sh)，从相同的 BERT 和 RAD-DINO 预训练权重初始化。每组 10 轮，batch 18，种子 456789，Beam 3。**统一沿用 B2-10 的 `gen_min_len=100` 和 `gen_max_len=150`。** 沿用 B2-10 的验证后先验更新及选模策略。

| 实验与训练日志 | GPU | tmux 会话 | 脚本模式 | 前缀长度 | 总下限 / 正文下限 | 词表大小 |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| [A2](../results/promptmrg_rad_dino_b2_a2_ep10_2026-12-18/longitudinal.log) | 1 | `pmrg_b2_a2_1218` | `b2_a2` | 1 | 100 / 99 | 30,527 |
| [T1](../results/promptmrg_rad_dino_b2_t1_ep10_2026-12-18/longitudinal.log) | 3 | `pmrg_b2_t1_1218` | `b2_t1` | 19 | 100 / 81 | 30,577 |
| [T2](../results/promptmrg_rad_dino_b2_t2_ep10_2026-12-18/longitudinal.log) | 4 | `pmrg_b2_t2_1218` | `b2_t2` | 19 | 100 / 81 | 5,225 |

各组保存 `longitudinal/report_decoder.json`，其中包含解码配置和有序词表条目。重载时保留该文件与权重在同一目录。测试入口分别传 `--cross_prompt`、`--report_tokenizer wp_top50` 或 `--report_tokenizer word --threshold 3`，并沿用 B2 默认生成参数、骨干、DQ 配置和数据路径。

首次启动用过不同的长度下限，三组均在第一轮验证前中止。旧日志归档在原目录名加 `_stopped_before_epoch1` 的目录中。正式训练从头启动，未继承中止运行的权重。早期 `_probe` 目录仅用于显存检查。

## 基线与研究范围

[单期基线记录](./2026-12-17-succeed-基线整理.md)中的 B2-10 使用 Longitudinal-MIMIC 的相同划分，只输入当前胸片。单期 DQ-E1 负责四分类，Decoder 接收 18 个状态，查询向量不直接送入 Decoder。[保存的配置](../results/promptmrg_rad_dino_b2_ep10_2026-12-17/longitudinal/disease_query_config.json)中 `longitudinal=null`，不读取历史片或历史报告，也没有纵向 K/V 增量。

[原始 10 轮运行](../results/promptmrg_rad_dino_b2_ep10_2026-12-17/longitudinal.best.json)按验证 CE-F1 选中第 9 轮。下表对应 `gen_min_len=100`、Beam 3、最多新增 150 个 token。

| 划分 | BLEU-4 | METEOR | ROUGE-L | CE-F1 |
| --- | ---: | ---: | ---: | ---: |
| 验证集，737 例 | 0.1101 | 0.1699 | 0.2816 | 0.5212 |
| 测试集，2,058 例 | 0.1075 | 0.1606 | 0.2698 | 0.5382 |

**E3-10 保留为纵向研究的对照。** 在固定双期输入下，可分别比较只增强 V、同时增强 K/V、按病种分别学习 K 与 V 的强度，再检验是否需要随患者变化。待机制明确后，再验证 A2 或 T1 的效果能否迁移到纵向模型。原 A1 只移动双期特征，单期模型没有这一路输入，因此移出本轮实验。

## 实验 A2 · 只后移 18 个硬 Prompt

| 组别 | Decoder 自注意力直接读取 | 交叉注意力直接读取 | 正文分词 |
| --- | --- | --- | --- |
| A0 / T0 · B2-10 | [DEC]、18 个状态、正文历史 | 196 个图像位置 | WordPiece |
| A2 · B2-10 + Prompt 后移 | [DEC]、正文历史 | 196 个图像位置 + 18 个病种状态位置 | WordPiece |
| T1 · B2-10 + 高频整词 | [DEC]、18 个状态、正文历史 | 196 个图像位置 | WordPiece + Top50 |

1. A2 以原有 18 个位置索引保留病种身份，结合对应的四类状态嵌入，映射到图像特征宽度后拼入交叉注意力。只把原有离散信息移到新位置，避免引入连续 DQ 特征、历史信息、门控或额外损失。记录新增投影参数及正文位置编码变化。
2. [训练样本](../dataset/medical_dataset.py#L96)当前会拼接状态与正文。A2 训练时从标签单独构造状态，正文输入去掉 18 个状态，推理时只用分类器预测。同步修改 [loss 掩码](../models/blip.py#L457)、首词预测、图像侧 mask、Beam 展开及缓存。每步生成都应能访问 214 个位置，输出按前缀 ID 数切片。
3. [每层解码器](../models/med.py#L540)先做自注意力，再做交叉注意力。关注后移能否减少正文重复，以及疾病状态和图像位置竞争是否损害侧别、否定和阳性召回。已有[单期 DQ 拼接或偏置](./2026-12-15-succeed-DiseaseQuery替换Prompt预测分支.md)保留了硬前缀，无法直接回答本次问题。

## 实验 T · 更换报告生成的分词粒度

暂按 **word-level（按整词建词表）** 理解论文里的说法。[R2Gen 原始实现](https://github.com/zhjohnchan/R2Gen/blob/main/modules/tokenizers.py)可作示例，尚未确认所指论文。WordPiece 是子词切分，Whole Word Masking 是预训练掩码策略。只替换最后的 `decode()` 无法改变模型逐步预测的单位。

| 组别 | 分词方式 | 737 份验证参考的平均长度 | 主要取舍 |
| --- | --- | ---: | --- |
| T0 | BERT WordPiece | 75.7 | 保留预训练词表，`pneumothorax` 拆成 6 段 |
| **T1** | 训练集高频 50 词整词化，其余仍用 WordPiece | 59.9 | 上述词变 1 步，`pleural effusion` 从 6 步变 2 步，保留罕见词拆分能力 |
| **T2** | 纯词级，建议先用训练词频 ≥3 | 54.5 | 旧构词规则下词表含 5,216 项，67 份报告共 76 个词次落入未知词 |
| T3 备选 | 仅训练语料拟合的胸片 BPE，5,200 项 | 56.1 | 若 T2 的罕见词受损，可用作近似同词表规模的子词对照 |

数据来自[现有统计](../results/analysis_tokenization_2026-12-18/summary.json)、[候选词](../results/analysis_tokenization_2026-12-18/top50.txt)和[BPE 对照](../results/analysis_tokenization_2026-12-18/compare_report_bpe.json)。长度使用清洗后最多 100 词的正文，标点可单占一项。词表大小按各自统计口径，T2 尚未加解码控制符。缩短序列只说明生成步数可能减少，BLEU 仍按还原后的文本计算。

**怎么切换**

1. [训练和测试共用的入口](../models/blip.py#L66)支持 `--report_tokenizer`，可选 `wordpiece`、`wp_top50` 或 `word`。三者保持 B2-10 的单期 DQ-E1 分类分支、18 个状态前缀和图像交叉注意力不变。[分词与权重映射实现](../models/report_vocab.py)
2. **T1** 按训练集词频 ×（原切分数 − 1）选词。先按完整空白分隔词匹配，未命中走原 WordPiece。直接 `add_tokens` 曾改变 87 份验证文本的解码结果。用本次保存的真实词表重新加载后，44,148 个正文 token 还原后与 T0 的 737 份文本全部一致。T2 同批参考报告共 40,184 个正文 token，包含 76 个未知词次。
3. **T2** 复用[旧词表构建逻辑](../modules/tokenizers.py#L17)，只从清洗后的训练集建表，固定阈值并保存映射。训练和评估统一沿用 `my_pre_caption`，避免二次清洗。旧类把起止都编码为 0，需适配独立 PAD、BOS、EOS、UNK 和四个状态符号，支持批量补齐、attention mask、ID 解码。参考报告保留原文，不经过有损词表。
4. **两组都需重新训练生成模型。** T1 保留旧 ID 并扩展输入嵌入和 LM 输出层。T2 按词重新映射权重，不能按行号照搬。建议用原子词向量均值初始化新增词，检查输出权重绑定、bias、特殊 ID 和重载一致性。保留 BERT 主体初始化。T2 同时改变词表规模与预训练权重复用程度，解释时单独说明。旧 GPT-2 实验还换过解码结构，无法单独回答这个问题。

## 配对比较与生成长度

B2-10、A2、T1、T2 全部使用原始长度参数，不按前缀或分词粒度换算。[生成代码](../models/blip.py#L625)将前缀计入最短总长度。A2 移走了 18 个状态，正文至少生成 99 个 WordPiece。T1 和 T2 各需至少 81 个正文 token，实际覆盖的词数随分词方式变化。汇报结果时同时记录正文词数、重复率和触顶率，帮助解释长度差异。

## 训练与选模

- 沿用[启动脚本](../scripts/run_promptmrg_rad_dino_base_probs.sh)的单期模式 `rad_dino_dq_e1` 和 10 轮预算。固定冻结 RAD-DINO、CLIP Top-21、batch 18、种子 456789、Beam 3、分类权重、学习率及调度。训练用真值状态，推理用预测状态。各组从相同的原始预训练模型初始化，不从 B2-10 第 9 轮或 E3-10 权重续训。
- [原训练器](../modules/trainer.py#L419)使用验证标签更新下一轮先验。若沿用历史结果，训练和选模配置须一致，并注明验证集局限。若改成固定训练集先验，需同步重跑 B2-10、A2 和 T1。两种先验策略的结果分开报告。
- 按验证 CE-F1 选模，另列固定末轮。锁定方案后再评估测试集。
- 重点看 BLEU-4、METEOR、ROUGE-L、CE-P、CE-R、CE-F1 和重复率，按患者做配对区间估计，分开检查短报告与长报告。两项改动分别有效后，再考虑组合和多种子复核。
