# 2026-12-17 · 单期 DQ-E1 视觉特征的 POS/NEG 二分类辅助监督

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

## 3. 对照与判断

沿用[单期对照](../results/promptmrg_rad_dino_dq_e1_long_base_probs_tau1.0_2026-12-16/longitudinal.best.json)的原始划分和初始化，独立训练 6 轮。只读当前片与 CLIP Top-21 检索特征，训练使用标注 Prompt，生成使用预测 Prompt。batch size 18，随机种子 456789，峰值学习率 $5\times10^{-5}$，Beam 3。

按验证集报告 CE-F1 选模。重点比较前 13 个病种的 POS → BLA 比例、前 14 个位置的 Prompt Example-F1，以及报告 CE-F1 和 BLEU-4。另记录二分类头的阳性、阴性召回率。对照测试集 CE-F1 为 **0.5335**，BLEU-4 为 **0.1128**。

## 4. 复现

在仓库根目录运行。新开关 `--dq_visual_binary_head true` 保留 DQ 四分类，旧开关 `--dq_aux_binary_head` 保持关闭。

```bash
bash scripts/run_promptmrg_rad_dino_base_probs.sh 6 \
  results/promptmrg_rad_dino_dq_e1_visual_binary_2026-12-17 \
  dq_e1_visual_binary data/mimic_cxr/base_probs_longitudinal.json 1.0
```

[训练日志](../results/promptmrg_rad_dino_dq_e1_visual_binary_2026-12-17/longitudinal.log) · [分支与梯度测试](../tests/test_dq_visual_binary.py)
