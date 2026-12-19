# 2026-12-16 · 纵向 Disease Query 如何进入 Self-Attention？（E2 / E3）

**10 轮结果。** E3 在第 8 轮取得最高验证集 CE-F1，测试集 CE-F1 为 **0.5515**，较同预算单期 B2-10 高 **1.34 个百分点**。6 轮时 E2、E3 的测试集 CE-F1 分别为 0.5341、0.5340，加入 Key 投影没有带来可见的额外增益。

假设上次检查有中等量左侧胸腔积液，这次只剩少量。Decoder 正在补全下面这句话。

> The left pleural effusion has …

接下来应该写 **decreased**。但如果上次积液更少，这次同样是少量，答案就可能变成 **increased**。两种情况下，胸腔积液对应的硬 Prompt 都是 `[POS]`。

**能否让 Decoder 读到这个阳性 Prompt 时，也读到同一病种的双期视觉证据？** E2 先改变这个位置能提供的内容，E3 再让证据参与决定模型该关注哪个位置。

## 1. 用一个抽屉理解 Q、K、V

把 18 个疾病 Prompt 想成 18 个抽屉，每个抽屉对应一个病种。

| Self-Attention | 直观理解 | 在上面的例子中 |
| --- | --- | --- |
| Query（Q） | 现在想找什么？ | 根据已写的半句话，寻找积液变化的线索 |
| Key（K） | 抽屉上的标签 | 帮助模型找到胸腔积液对应的位置 |
| Value（V） | 抽屉里的内容 | 模型从这个位置实际读到的信息 |

在一个注意力头中，当前位置的 Query 会和所有可见位置的 Key 匹配，得到各位置的注意力权重。模型再按这些权重对 Value 加权求和。**Q 和 K 共同决定每个位置占多大权重，V 决定这个位置提供什么内容。**

## 2. E2 为什么先改 Value？

上游 Disease Query 先结合历史报告和历史片，再带着历史信息读取当前片。把第 $i$ 个病种的当前特征、历史特征及两者的差异合成纵向向量 $D_i$。E2 把它加到对应疾病 Prompt 的 Value 上。

$$
V_i' = V_i + \alpha_v W_v D_i
$$

$W_v$ 把纵向特征投影到 Value 的空间，$\alpha_v$ 控制加入的强度。假设某个头给积液位置分配了 40% 的注意力，原有内容和新增证据都会乘上这个权重。

$$
0.4 V_i' = \underbrace{0.4 V_i}_{\text{原有内容}} + \underbrace{0.4 \alpha_v W_v D_i}_{\text{双期证据}}
$$

这解释了 E2 的机会和局限。模型读积液 Prompt 时，可以同时获得双期证据。可如果这个头只给积液位置 **2%** 的注意力，同一份新增证据对输出的贡献就只有前面的 **1/20**。这里的权重仅作示意。

## 3. E3 为什么还要改 Key？

我们在单期 DQ-E1 上抽查了 128 个验证样本。预测疾病词时，Decoder 后四层分给对应疾病 Prompt 的平均注意力是 **0.93%**，与随机错配期望相同。这提示我们，模型即使经常看 Prompt，也可能在写积液时没有重点看积液位置。[探针数据与统计口径](../正在跟进/2026-12-16-纵向DiseaseQuery/2026-12-16-纵向DiseaseQuery与Decoder自注意力注入.md)

E3 沿用 E2 的 Value，再把同一份 $D_i$ 投影到 Key 上。

$$
K_i' = K_i + \alpha_k W_k D_i
$$

这样，Decoder 在计算“当前这句话与积液位置有多匹配”时，就能考虑双期积液特征。用抽屉来比喻，**E2 往抽屉里放入双期证据，E3 还用这份证据补充抽屉标签，帮助模型找到它。**

## 4. 实验怎么比？

三组共用纵向 Disease Query 和 18 个当前硬 Prompt。E2、E3 在 Self-Attention 完成投影后，只对 18 个疾病位置加入增量。6 轮对照中，两组采用相同的纵向特征、训练步数和解码设置。

| 实验 | 改动 | 对照要回答的问题 |
| --- | --- | --- |
| E1 · 纵向 DQ | 历史信息通过当前硬 Prompt 影响生成 | 作为生成基线 |
| E2 · 仅 V | 把双期证据放入对应位置的 Value | 相比 E1，报告能否更准确地写出变化？ |
| E3 · K + V | 在 E2 上增加 Key 投影 | 相比 E2，模型能否把变化写到正确的病种上？ |

报告 CE-F1 衡量阳性病种重合程度。参考写“肺水肿好转、胸腔积液增多”，生成写“肺水肿增多、胸腔积液好转”，病种可以完全匹配，两个方向却都写错。

## 5. 实验结果

6 轮组包含单期 B2（早期记录中的 E0）、纵向 E1、E2、E3。10 轮组仅比较 B2-10 和 E3-10，均从头训练。两组都沿用[单期基线](2026-12-17-单期基线-B1-B2-B2-10.md)的划分、先验、随机种子和生成参数。

按验证集报告 CE-F1 选模。从 BLEU-1 到 CE-F1 各列均为选中权重在 2,058 例测试集上的结果。差值按原始精度计算。

| 模型 | 选中轮次 | Val CE-F1 | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CE-P | CE-R | CE-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | 6 | 0.5050 | 0.3998 | 0.1128 | 0.1610 | 0.2737 | 0.5493 | 0.5789 | 0.5335 |
| E1 | 5 | 0.5118 | 0.3986 | 0.1118 | 0.1616 | 0.2726 | 0.5474 | 0.5759 | 0.5303 |
| E2 | 6 | 0.5127 | 0.3934 | 0.1099 | 0.1591 | 0.2706 | 0.5496 | 0.5824 | 0.5341 |
| E3 | 5 | 0.5153 | 0.3981 | 0.1101 | 0.1618 | 0.2724 | 0.5502 | 0.5825 | 0.5340 |
| B2-10 | 9 | 0.5212 | 0.3951 | 0.1075 | 0.1606 | 0.2698 | 0.5495 | 0.5888 | 0.5382 |
| E3-10 | 8 | 0.5246 | 0.3947 | 0.1081 | 0.1616 | 0.2700 | 0.5588 | 0.6082 | 0.5515 |

### 逐轮结果

加粗轮次为验证集选中的权重。

| 模型 | 轮次 | Train Loss | Val CE-F1 | Test CE-F1 | Test BLEU-4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E2 | 1 | 5.6801 | 0.3819 | 0.4336 | 0.1043 |
| E2 | 2 | 4.8755 | 0.4561 | 0.4893 | 0.1096 |
| E2 | 3 | 4.7316 | 0.4992 | 0.5269 | 0.1064 |
| E2 | 4 | 4.6331 | 0.4990 | 0.5228 | 0.1103 |
| E2 | 5 | 4.5624 | 0.5114 | 0.5313 | 0.1121 |
| E2 | **6** | 4.5247 | 0.5127 | 0.5341 | 0.1099 |
| E3 | 1 | 5.6778 | 0.3992 | 0.4412 | 0.1022 |
| E3 | 2 | 4.8766 | 0.4787 | 0.4950 | 0.1089 |
| E3 | 3 | 4.7325 | 0.5036 | 0.5300 | 0.1082 |
| E3 | 4 | 4.6337 | 0.5046 | 0.5273 | 0.1112 |
| E3 | **5** | 4.5628 | 0.5153 | 0.5340 | 0.1101 |
| E3 | 6 | 4.5247 | 0.5032 | 0.5393 | 0.1104 |
| E3-10 | 1 | 5.6778 | 0.3992 | 0.4412 | 0.1022 |
| E3-10 | 2 | 4.8838 | 0.4764 | 0.4913 | 0.1085 |
| E3-10 | 3 | 4.7448 | 0.4864 | 0.5334 | 0.1070 |
| E3-10 | 4 | 4.6490 | 0.4991 | 0.5252 | 0.1115 |
| E3-10 | 5 | 4.5658 | 0.5155 | 0.5424 | 0.1128 |
| E3-10 | 6 | 4.4887 | 0.5072 | 0.5342 | 0.1097 |
| E3-10 | 7 | 4.4187 | 0.5107 | 0.5433 | 0.1108 |
| E3-10 | **8** | 4.3591 | 0.5246 | 0.5515 | 0.1081 |
| E3-10 | 9 | 4.3151 | 0.5135 | 0.5396 | 0.1087 |
| E3-10 | 10 | 4.2881 | 0.5215 | 0.5473 | 0.1111 |

### 现象与可能原因

- **6 轮。** E3 比 B2 的测试集 CE-F1 高 0.06 个百分点，和 E2 几乎相同。固定 E3 权重和硬 Prompt，关闭 K/V 增量后，验证集 CE-F1 从 0.5153 降至 0.5029。开启减关闭的患者级配对 95% 区间为 [−0.0042, 0.0300]，包含零。[强度消融](../../results/analysis_long_dq_val_2026-12-17/metrics.csv) · [配对统计](../../results/analysis_long_dq_val_2026-12-17/summary.json) · [逐例对照](../../results/analysis_long_dq_val_2026-12-17/review.html)
- **10 轮。** 第 3 至第 10 轮，E3-10 的测试集 CE-F1 均高于同期 B2-10。各自按验证集选模后，精确率高 0.93 个百分点，召回率高 1.94 个百分点。双期特征可能帮助模型识别当前仍存在的病灶。10 轮组同时引入历史输入和 K/V 注入，无法单独归因于 Key 投影。
- **训练预算。** E3-10 比 E3 的测试集 CE-F1 高 1.75 个百分点，BLEU-4 低 0.0020。总轮数改变了余弦衰减速度，且每种配置只有一个随机种子。

## 6. 复现与记录

[统一启动脚本](../../scripts/run_promptmrg_rad_dino_base_probs.sh)使用下列模式。每次复跑使用新目录。

```bash
EPOCHS=6 BATCH_SIZE=18 bash scripts/run_promptmrg_rad_dino_base_probs.sh 5 \
  results/repro_e2 long_dq_e2 data/mimic_cxr/base_probs_longitudinal.json 1.0
EPOCHS=6 BATCH_SIZE=18 bash scripts/run_promptmrg_rad_dino_base_probs.sh 6 \
  results/repro_e3 long_dq_e3 data/mimic_cxr/base_probs_longitudinal.json 1.0
EPOCHS=10 BATCH_SIZE=18 bash scripts/run_promptmrg_rad_dino_base_probs.sh 4 \
  results/repro_e3_ep10 long_dq_e3 data/mimic_cxr/base_probs_longitudinal.json 1.0
```

- E1　[训练日志](../../results/promptmrg_rad_dino_long_dq_e1_2026-12-16/longitudinal.log) · [配置](../../results/promptmrg_rad_dino_long_dq_e1_2026-12-16/longitudinal/visual_backbone_config.json) · [DQ 配置](../../results/promptmrg_rad_dino_long_dq_e1_2026-12-16/longitudinal/disease_query_config.json) · [最佳权重](../../results/promptmrg_rad_dino_long_dq_e1_2026-12-16/longitudinal/model_best.pth) · [指标](../../results/promptmrg_rad_dino_long_dq_e1_2026-12-16/longitudinal.best.json)
- E2　[训练日志](../../results/promptmrg_rad_dino_long_dq_e2_2026-12-16/longitudinal.log) · [配置](../../results/promptmrg_rad_dino_long_dq_e2_2026-12-16/longitudinal/visual_backbone_config.json) · [DQ 配置](../../results/promptmrg_rad_dino_long_dq_e2_2026-12-16/longitudinal/disease_query_config.json) · [最佳权重](../../results/promptmrg_rad_dino_long_dq_e2_2026-12-16/longitudinal/model_best.pth) · [指标](../../results/promptmrg_rad_dino_long_dq_e2_2026-12-16/longitudinal.best.json)
- E3　[训练日志](../../results/promptmrg_rad_dino_long_dq_e3_2026-12-16/longitudinal.log) · [配置](../../results/promptmrg_rad_dino_long_dq_e3_2026-12-16/longitudinal/visual_backbone_config.json) · [DQ 配置](../../results/promptmrg_rad_dino_long_dq_e3_2026-12-16/longitudinal/disease_query_config.json) · [最佳权重](../../results/promptmrg_rad_dino_long_dq_e3_2026-12-16/longitudinal/model_best.pth) · [指标](../../results/promptmrg_rad_dino_long_dq_e3_2026-12-16/longitudinal.best.json)
- E3-10　[训练日志](../../results/promptmrg_rad_dino_long_dq_e3_ep10_2026-12-17/longitudinal.log) · [配置](../../results/promptmrg_rad_dino_long_dq_e3_ep10_2026-12-17/longitudinal/visual_backbone_config.json) · [DQ 配置](../../results/promptmrg_rad_dino_long_dq_e3_ep10_2026-12-17/longitudinal/disease_query_config.json) · [最佳权重](../../results/promptmrg_rad_dino_long_dq_e3_ep10_2026-12-17/longitudinal/model_best.pth) · [指标](../../results/promptmrg_rad_dino_long_dq_e3_ep10_2026-12-17/longitudinal.best.json)

相关对照见[E4 病种级进展监督](../失败实验/2026-12-17-纵向E4病种级进展监督.md)。
