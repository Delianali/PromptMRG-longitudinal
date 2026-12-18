# 2026-12-17 · 单期 DQ-E1 视觉特征的 POS/NEG 二分类辅助监督

**6 轮结果。** 辅助监督使验证集报告 CE-F1 从 0.5050 提高至 0.5130，但测试集从 0.5335 降至 **0.5230**。选中权重的视觉二分类头在测试集上识别出 91.45% 的明确阳性位点，四分类 Prompt 仍将 28.47% 的阳性位点标为未提及。

## 1. 动机

[单期 DQ-E1](./2026-12-15-succeed-DiseaseQuery替换Prompt预测分支.md) 将读图特征、全局视觉残差和 CLIP 检索报告特征融合后，预测 18 个四分类 Prompt。四分类同时涉及病灶状态和医生是否提及该病种。例如，同样没有气胸，报告可以明确写“无气胸”或完全略过，对应 `NEG` 和 `BLA`。

**本实验检验一个问题**。在融合前直接监督 Disease Query 区分明确阳性和阴性，能否减少四分类把阳性预测成 `BLA` 的情况，并改善生成报告？

## 2. 实验设计

令 $q_i$ 为第 $i$ 个疾病 Query 读完当前片原生 Patch 后的特征。保留 DQ-E1 主分支，只增加一个训练用的逐病种线性头。

| 分支 | 输入 | 监督与用途 |
| --- | --- | --- |
| 原四分类 | $q_i$ 加全局视觉残差，再拼接检索特征 | 18 个位置预测 BLA、POS、NEG、UNC，继续生成硬 Prompt |
| 新增二分类 | 直接读取 $q_i$，不做 `detach()` | 前 13 个病种预测 POS 或 NEG，梯度回传到读图层，不改写 Prompt |

$$
\mathcal L = \mathcal L_{\mathrm{LM}} + 4\mathcal L_{\mathrm{4cls}} + 1.0\mathcal L_{\mathrm{bin}}
$$

二分类使用 BCEWithLogits，按批内有效位点取均值。POS 为 1、NEG 为 0，BLA 和 UNC 跳过。No Finding 和 4 个辅助位置只参与原四分类。全部训练样本保留，二分类共用 175,425 个阳性和 200,459 个阴性标签。标签来自报告，不能直接证明病灶定位正确。

## 3. 实验结果

沿用[单期对照](../results/promptmrg_rad_dino_dq_e1_long_base_probs_tau1.0_2026-12-16/longitudinal.best.json)的原始划分和初始化，独立训练 6 轮。只读当前片与 CLIP Top-21 检索特征，训练使用标注 Prompt，生成使用预测 Prompt。batch size 18，随机种子 456789，峰值学习率 $5\times10^{-5}$，Beam 3。

按验证集报告 CE-F1 选模。从 BLEU-1 到 CE-F1 各列均为选中权重在 2,058 例测试集上的结果。差值按原始精度计算。

| 模型 | 选中轮次 | Val CE-F1 | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CE-P | CE-R | CE-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | 6 | 0.5050 | 0.3998 | 0.1128 | 0.1610 | 0.2737 | 0.5493 | 0.5789 | 0.5335 |
| 视觉二分类 | 5 | 0.5130 | 0.3976 | 0.1104 | 0.1604 | 0.2725 | 0.5387 | 0.5676 | 0.5230 |

### 逐轮结果

加粗轮次为验证集选中的权重。

| 模型 | 轮次 | Train Loss | Val CE-F1 | Test CE-F1 | Test BLEU-4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 视觉二分类 | 1 | 6.0048 | 0.4273 | 0.4437 | 0.1012 |
| 视觉二分类 | 2 | 5.1336 | 0.4703 | 0.4897 | 0.1008 |
| 视觉二分类 | 3 | 4.9865 | 0.4965 | 0.5112 | 0.1094 |
| 视觉二分类 | 4 | 4.8865 | 0.4932 | 0.5138 | 0.1069 |
| 视觉二分类 | **5** | 4.8167 | 0.5130 | 0.5230 | 0.1104 |
| 视觉二分类 | 6 | 4.7798 | 0.5082 | 0.5286 | 0.1087 |

### 第 5 轮的分类结果

| 划分 | Prompt F1 | 阳性 → BLA | 视觉阳性召回率 | 视觉阴性召回率 |
| --- | ---: | ---: | ---: | ---: |
| 验证集 | 0.5355 | 0.3119 | 0.9092 | 0.9205 |
| 测试集 | 0.5534 | 0.2847 | 0.9145 | 0.8743 |

[训练器统计](../modules/trainer.py#L15)按前 14 个位置逐例计算 Prompt 阳性 F1，其余三项统计前 13 个病种。视觉头只在标签明确的阳性或阴性位点上计算召回，四分类头还要决定是否提及。

### 第 3 轮权重的 BLA 补救分析

下面是固定第 3 轮权重、在 737 例验证集上改写未提及提示的独立分析。视觉筛选要求四分类和二分类的阳性或阴性判断一致，且视觉置信度至少为 0.8。等量对照按病种和改写方向匹配次数，仅用四分类分数排序。

| 处理方式 | 改写数 | 补回阳性 | 参考未提及但生成阳性 | 报告 CE-P | 报告 CE-R | 报告 CE-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 保留原始 Prompt | 0 | 14 | 45 | 0.5197 | 0.5248 | 0.4965 |
| 仅按四分类分数筛选 | 1,384 | 116 | 324 | 0.4888 | 0.5709 | 0.4969 |
| 叠加视觉筛选 | 1,074 | 99 | 248 | 0.5115 | 0.5751 | 0.5134 |
| 四分类等量对照 | 1,074 | 98 | 233 | 0.5095 | 0.5701 | 0.5090 |

计数限于原始 Prompt 为 `[BLA]` 的病种位点。补回阳性指参考和生成报告都为阳性。参考未提及不等同于临床阴性。[干预规则](../scripts/eval_bla_rescue.py#L21) · [对照表](../results/analysis_bla_rescue_val_ep3_2026-12-17/val/comparison.csv) · [患者级配对统计](../results/analysis_bla_rescue_val_ep3_2026-12-17/val/summary.json)

### 现象与可能原因

二分类训练跳过 BLA 和 UNC，对明确阳性与阴性的监督没有直接约束“是否提及”。这可能解释了视觉头召回率较高、四分类仍有遗漏的现象。

视觉筛选比原始 Prompt 多补回 85 个阳性位点，同时多出 203 个参考未提及但生成阳性的位点。与等量对照相比只多补回 1 个，CE-F1 差值为 +0.0044，患者级配对 95% 区间为 [−0.0040, 0.0133]。现有数据无法确认视觉筛选相对等量改写有稳定优势。

## 4. 复现

在仓库根目录运行。新开关 `--dq_visual_binary_head true` 保留 DQ 四分类，旧开关 `--dq_aux_binary_head` 保持关闭。

```bash
EPOCHS=6 BATCH_SIZE=18 bash scripts/run_promptmrg_rad_dino_base_probs.sh 6 \
  results/repro_visual_binary \
  dq_e1_visual_binary data/mimic_cxr/base_probs_longitudinal.json 1.0
```

- 视觉二分类　[训练日志](../results/promptmrg_rad_dino_dq_e1_visual_binary_2026-12-17/longitudinal.log) · [配置](../results/promptmrg_rad_dino_dq_e1_visual_binary_2026-12-17/longitudinal/visual_backbone_config.json) · [DQ 配置](../results/promptmrg_rad_dino_dq_e1_visual_binary_2026-12-17/longitudinal/disease_query_config.json) · [最佳权重](../results/promptmrg_rad_dino_dq_e1_visual_binary_2026-12-17/longitudinal/model_best.pth)

[分支与梯度测试](../tests/test_dq_visual_binary.py)
