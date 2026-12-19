# 2026-12-16 · 纵向 Disease Query 与 Decoder Self-Attention 注入实验方案

**创新点一**　以 PromptMRG + RAD-DINO + DQ-E1 为单期基线，比较 E1、E2、E3 三组实验。

同一个病种 Query 贯穿读片和写报告两个环节。读片时，历史报告和历史图像引导 Query 在当前片上核验病灶。写报告时，Decoder 通过对应的硬 Prompt 位置读取该病种的双期视觉证据。

| 实验 | Disease Query 如何读图 | Decoder 如何使用纵向信息 | 核心问题 |
| --- | --- | --- | --- |
| E0 · 已有单期基线 DQ-E1 | 静态 Query 读当前片 | 当前硬 Prompt | 单期参照 |
| E1 · 纵向 DQ | 历史图文引导 Query 读当前片 | 校准后的当前硬 Prompt | 历史信息能否提高当前分类准确率？ |
| E2 · 纵向 DQ + V | 同 E1 | 在病种 Prompt 的 Value 中加入纵向视觉信息 | 读取 Prompt 时能否同时利用双期证据？ |
| E3 · 纵向 DQ + K/V | 同 E1 | 在同一位置同时增强 Key 和 Value | 让纵向证据参与注意力分配，能否进一步改善病种与变化的对应关系？ |

## 一、动机

### 1. Disease Query 怎样利用患者历史？

单期 DQ-E1 用同一组 18 个可学习 Query 查询所有患者的当前胸片。替换原分类分支后，Test 上游 Prompt Example-F1 从 0.5233 提高到 0.5579，报告 CE-F1 从 0.5090 提高到 0.5335。下一步要验证，患者自己的历史信息能否进一步帮助模型发现残余病灶、识别新发异常，并减少对已消退病灶的误报。[DQ-E1 实验记录](../../成功实验/2026-12-15-单期DQ-E1替换Prompt预测分支.md)

以胸腔积液为例，历史报告中的 “moderate left pleural effusion” 提供了病种、侧别和程度。历史片提供这位患者当时的视觉参照。将二者写入积液 Query 后，模型可以带着上次的发现复查当前片，最终仍由当前片的读出结果预测本期状态。

### 2. Decoder 怎样在写某个病种时读到它的纵向视觉证据？

同样是当前积液阳性，较前减少、较前增多和基本稳定都对应同一个 `[POS]`。即使分类完全正确，硬 Prompt 也无法表达这三种差别。前期换图实验还发现，固定 Prompt 并换图后，410 个疾病结论相反的位点中，只有 55 个随新图改变。值得检验的是，能否借助 Decoder 已在使用的 Self-Attention，把双期证据直接送到对应的疾病位置。[Decoder 诊断记录](../../阶段总结与汇报/2026-12-16-实验进展梳理.md)

已有探针把各头取平均，再对 18 个 Prompt 位置求和。这个总量无法回答模型写到积液时是否关注积液位置。为此，对 E0 的 128 个随机验证样本做了补充探针，使用当前真实图像、模型预测的硬 Prompt 和参考正文，在预测疾病词首个子词前统计注意力。共匹配 118 份报告中的 456 个疾病词位置。[原探针统计方式](../../../scripts/eval_promptmrg_attention_bias.py#L373)

| Decoder 层（从 0 开始） | 18 个 Prompt 总注意力 | 对应病种位置注意力 | 随机错配期望 | 对应病种在 18 个位置中排名第一的比例 |
| --- | ---: | ---: | ---: | ---: |
| 0–3 | 12.01% | 0.96% | 0.67% | 16.23% |
| 4–7 | 17.97% | 1.12% | 1.05% | 8.99% |
| 8–11 | 18.17% | 0.93% | 0.93% | 2.85% |

随机错配期望按各疾病词的频率，对其对应位置在全部匹配词上的平均注意力加权。后四层中，对应位置与错配期望接近。这是小样本、跨头平均的观察，个别头仍可能有病种偏好。**E2 测试已有注意力能读出多少新增内容，E3 再测试让 Key 参与选择病种位置的价值。**

## 二、E1 · 历史图文引导当前 Disease Query

两期图像共用冻结的 RAD-DINO，各产生 $1369\times768$ 个特征值（$37\times37$ 个 Patch）。历史报告经冻结的医学文本编码器得到序列特征。图像 Patch 和文本特征分别投影到 512 维。以下省略 batch 维，$Q_0$ 为 $18\times512$ 的基础 Query。

**先读历史报告，再读历史图像。** 每个 Query 从历史报告 $R_p$ 中提取与该病种相关的语义 $T$，再带着这些信息查询历史片 $V_p$，得到患者特异性的历史疾病表征 $H$。

$$
T=\operatorname{CrossAttn}(Q_0,R_p,R_p),\qquad
H=\operatorname{DQ}(Q_0+W_tT,V_p)
$$

**用历史表征调整当前 Query。** 将历史信息以残差形式加到基础 Query 上，再用共享的两层 Disease Query Transformer 读取当前原生 Patch $V_c$。

$$
Q_c=Q_0+\alpha W_hH,\qquad C=\operatorname{DQ}(Q_c,V_c)
$$

$\alpha$ 为可学习的历史引导强度，初值为 0.02。调整后的 Query 读取一次当前片，再结合当前全局视觉残差和 CLIP 检索特征预测 18 个四分类硬 Prompt。E1 通过这 18 个分类结果将纵向信息传给 Decoder。

## 三、E2 / E3 · 把纵向视觉信息写入 Self-Attention

将同一病种的当前表征、历史表征和有向差分投影为一个向量，得到与 18 个硬 Prompt 一一对应的纵向表征。

$$
D_i=W_d[C_i\,;\,H_i\,;\,C_i-H_i],\qquad D\in\mathbb{R}^{18\times512}
$$

$C_i-H_i$ 是包含历史语义的特征差。是否学到好转、恶化等方向，需要从生成结果验证。

在 BERT Decoder 的 Self-Attention 中，正文位置 $t$ 通过 $Q_tK_i^\top$ 决定对位置 $i$ 分配多少注意力，再按此权重读取 $V_i$。两个实验都只增强 `[DEC]` 后的 18 个疾病位置，保留原有硬 Prompt 词嵌入、序列长度和当前图像 Cross-Attention。[Self-Attention 实现](../../../models/med.py#L150)

| 方案 | 疾病位置的 Key | 疾病位置的 Value |
| --- | --- | --- |
| E1 | $K_i$ | $V_i$ |
| E2 | $K_i$ | $V_i+\alpha_v W_vD_i$ |
| E3 | $K_i+\alpha_k W_kD_i$ | $V_i+\alpha_v W_vD_i$ |

**E2 改变读到的内容。** 例如写到 “The left pleural effusion has …” 时，Decoder 只要关注积液 Prompt，就可以同时读到当前阳性状态和双期积液特征。

**E3 进一步改变关注的位置。** 同一份双期特征还参与计算积液位置的 Key，使下一词预测有机会根据当前文本和病种证据选择对应位置。E3 相对 E2 的唯一结构增量是 Key 投影。

各层都将增量投影到 768 维，按原有 12 个头拆分。K/V 增量投影零初始化，缩放系数初值为 1。推理时只在首次处理 Prompt 时注入，后续直接复用缓存。[E2 与 E3 的区别及首轮结果](../../成功实验/2026-12-16-纵向E2与E3的Self-Attention注入对照.md)

## 四、对照与判断标准

E0 采用 `DQ-E1 + base_probs_longitudinal.json`，CLIP 检索 $K=21$，Beam Size 为 3。已有 Test 结果为 BLEU-4 **0.1128**、METEOR **0.1610**、ROUGE-L **0.2737**、CE-F1 **0.5335**。[单期基线结果](../../../results/promptmrg_rad_dino_dq_e1_long_base_probs_tau1.0_2026-12-16/longitudinal.best.json)

- **E1 对 E0**　重点看 Prompt Example-F1、报告 CE-P/R/F1，以及历史明确阴性转当前阳性的召回率、历史阳性转当前明确阴性后仍误报阳性的比例。未提及和不确定单列。
- **E2 对 E1**　重点看 BLEU-4、METEOR、ROUGE-L 与 CE-F1。
- **E3 对 E2**　比较对应病种位置的注意力和生成报告的病种—变化方向匹配 F1。固定当前图像和硬 Prompt，打乱 $D$ 的病种顺序，观察正确比较描述是否减少。注意力变化仅作辅助解释。

首轮沿用 $\mathcal L=\mathcal L_{\mathrm{LM}}+4\mathcal L_{\mathrm{cls}}$。E2/E3 在投影前对 $C,H$ 使用 `detach()`，让生成损失训练纵向投影和 Decoder，分类损失训练上游 DQ。三组统一按验证集 CE-F1 选择 checkpoint。

## 五、首轮运行设置

- 直接使用 `mimic_annotation_promptmrg_longitudinal.json` 的原始配对。训练、验证、测试分别为 92,374、737、2,058 对，全部读取配套图像和报告的 MedCLIP 句向量，不按时间筛选。
- E1、E2、E3 分别使用 GPU 4、5、6，按相同初始配置独立训练 6 个 epoch。随机种子 456789，batch size 18，初始学习率 $5\times10^{-5}$。
- 沿用 E0 的训练流程。训练时用标注硬 Prompt，生成时用预测硬 Prompt。类别先验从 `base_probs_longitudinal.json` 初始化，每轮验证后用验证集标签和预测更新。
- 训练日志记录文本指标和报告 CE 指标。Prompt、注意力和变化方向的分析需在选出 checkpoint 后另做。
- [启动脚本](../../../scripts/run_promptmrg_rad_dino_base_probs.sh) 的模式分别为 `long_dq_e1`、`long_dq_e2`、`long_dq_e3`。日志位于 `results/promptmrg_rad_dino_long_dq_e{1,2,3}_2026-12-16/longitudinal.log`。

## 六、2026-12-17 · E4 病种级进展监督

E4 沿用 E3 的 K/V 注入方式，增加能回传到两期 Disease Query 的进展分类损失。[实验动机、设计与评价方法](../../失败实验/2026-12-17-纵向E4病种级进展监督.md) · [训练日志](../../../results/promptmrg_rad_dino_long_dq_e4_2026-12-17/longitudinal.log)
