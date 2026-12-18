# 2026-12-17 · B2-FT2 微调 RAD-DINO 最后两层

**两种训练预算下，解冻末两层均未提高测试集报告 CE-F1。** FT2 相比同预算冻结基线，6 轮低 0.55 个百分点，10 轮低 0.41 个百分点。10 轮时 BLEU-4 较高，但召回率较低。

## 1. 动机

按 [6 轮 B2 验证集逐例结果](../results/analysis_long_dq_val_2026-12-17/e0.jsonl)统计 737 例的前 13 个病种。以 CheXbert 对参考报告的标注为准，1,398 个阳性位点中有 440 个被 Prompt 预测为 `[BLA]`（31.47%）。这 440 个位点中，生成报告仅写出 14 个阳性。同期预测为 `[POS]` 的 924 个阳性位点中，生成报告写出了 841 个。

这种关联提示改善 Prompt 可能减少漏报，但报告是否提及病种也受书写习惯影响。用 B2-FT2 检验调整视觉特征是否有帮助。

## 2. 对照设计

沿用[单期基线 B2](./2026-12-17-succeed-基线整理.md) 的初始化，分别从头训练 6 轮和 10 轮。RAD-DINO 共 12 个 Transformer 块，按零起始编号解冻第 10、11 块和最终 LayerNorm。嵌入层及前 10 块保持冻结。DQ-E1 读取原生 patch，Decoder 读取压缩投影后的视觉特征，损失保持为 $\mathcal L_{\rm LM}+4\mathcal L_{\rm cls}$。

| 设置 | B2 | B2-FT2 |
| --- | --- | --- |
| RAD-DINO 主干 | 全冻结 | 末两块和最终 LayerNorm 可训练 |
| 主干学习率（预热起点 → 峰值 → 下限） | 无 | `5e-8 → 5e-6 → 5e-7` |
| 压缩层、投影、DQ-E1、Decoder 等 | `5e-7 → 5e-5 → 5e-6` | 同 B2 |
| 视觉主干前向 | BF16 自动混合精度 | 同 B2，解冻部分保留梯度 |

- 使用 Longitudinal-MIMIC 原划分（92,374 / 737 / 2,058），只读 518 × 518 当前片和 CLIP Top-21。训练用标注 Prompt，验证和测试用预测 Prompt。先验从 `base_probs_longitudinal.json` 开始，τ 为 1.0，沿用每轮验证后更新先验的规则，因此验证集并非完全独立。
- 单卡 batch size 18，随机种子 456789。AdamW 权重衰减 0.05，梯度范数上限 1.0，预热 2,000 步后沿用 B2 的余弦调度。Cross-Attention 学习率倍率 1×。Beam 3，生成长度 100–150。

## 3. 实验结果

按验证集报告 CE-F1 选模。从 BLEU-1 到 CE-F1 各列均为选中权重在 2,058 例测试集上的结果。差值按原始精度计算。

| 模型 | 选中轮次 | Val CE-F1 | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CE-P | CE-R | CE-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 | 6 | 0.5050 | 0.3998 | 0.1128 | 0.1610 | 0.2737 | 0.5493 | 0.5789 | 0.5335 |
| FT2 | 6 | 0.5128 | 0.3968 | 0.1109 | 0.1601 | 0.2717 | 0.5444 | 0.5738 | 0.5280 |
| B2-10 | 9 | 0.5212 | 0.3951 | 0.1075 | 0.1606 | 0.2698 | 0.5495 | 0.5888 | 0.5382 |
| FT2-10 | 6 | 0.5118 | 0.3964 | 0.1111 | 0.1602 | 0.2707 | 0.5503 | 0.5795 | 0.5340 |

### 逐轮结果

加粗轮次为验证集选中的权重。

| 模型 | 轮次 | Train Loss | Val CE-F1 | Test CE-F1 | Test BLEU-4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FT2 | 1 | 5.6986 | 0.4140 | 0.4414 | 0.1013 |
| FT2 | 2 | 4.8911 | 0.4762 | 0.4962 | 0.1054 |
| FT2 | 3 | 4.7495 | 0.5030 | 0.5159 | 0.1098 |
| FT2 | 4 | 4.6517 | 0.4833 | 0.5131 | 0.1079 |
| FT2 | 5 | 4.5827 | 0.4966 | 0.5206 | 0.1088 |
| FT2 | **6** | 4.5460 | 0.5128 | 0.5280 | 0.1109 |
| FT2-10 | 1 | 5.6979 | 0.4206 | 0.4354 | 0.1024 |
| FT2-10 | 2 | 4.8977 | 0.4724 | 0.4936 | 0.1029 |
| FT2-10 | 3 | 4.7598 | 0.4947 | 0.5168 | 0.1079 |
| FT2-10 | 4 | 4.6628 | 0.4990 | 0.5186 | 0.1099 |
| FT2-10 | 5 | 4.5794 | 0.5051 | 0.5226 | 0.1125 |
| FT2-10 | **6** | 4.5025 | 0.5118 | 0.5340 | 0.1111 |
| FT2-10 | 7 | 4.4323 | 0.5098 | 0.5309 | 0.1092 |
| FT2-10 | 8 | 4.3750 | 0.5068 | 0.5354 | 0.1085 |
| FT2-10 | 9 | 4.3323 | 0.5103 | 0.5357 | 0.1049 |
| FT2-10 | 10 | 4.3049 | 0.5063 | 0.5304 | 0.1079 |

### 现象与可能原因

6 轮时，FT2 的验证集 CE-F1 高于 B2，但测试集精确率和召回率均较低。10 轮时，FT2-10 的测试集精确率与 B2-10 接近，召回率低 0.93 个百分点。第 7 至第 10 轮，FT2-10 的验证集 CE-F1 均未超过第 6 轮。

报告损失和分类损失共同更新视觉主干，优化文本匹配与找回阳性病种的效果可能不同。现有日志没有提供 FT2 与 B2 在相同漏报位点上的配对统计，无法把召回差异归于具体的视觉识别错误。

## 4. 显存测试与复现

在 GPU 7 上使用相同的启动参数，先对真实训练批次执行 5 步前向、反向、梯度裁剪和 AdamW 更新，再做一个验证批次的 Beam 3 生成。核对显存峰值、梯度与学习率。测试独立退出，不保存模型。通过后从初始权重启动正式训练。

```bash
run=scripts/run_promptmrg_rad_dino_base_probs.sh
out=results/repro_ft2
prior=data/mimic_cxr/base_probs_longitudinal.json
BATCH_SIZE=18 MEMORY_PROBE_STEPS=5 bash "$run" 7 "${out}_probe" b2_ft2 "$prior" 1.0
EPOCHS=6 BATCH_SIZE=18 bash "$run" 7 "$out" b2_ft2 "$prior" 1.0
EPOCHS=10 BATCH_SIZE=18 bash "$run" 7 "$out-ep10" b2_ft2 "$prior" 1.0
```

[显存测试日志](../results/promptmrg_rad_dino_b2_ft2_2026-12-17_probe/longitudinal.log)

### GPU 7 实测

NVIDIA A100-SXM4-80GB，batch size 18。以下为 PyTorch 分阶段记录的显存峰值，预留量包含缓存。短测覆盖了 AdamW 状态初始化和验证生成，完整训练中不同长度报告的占用可能变化。

| 阶段 | 峰值已分配 | 峰值已预留 | 阶段结束时设备空闲 |
| --- | ---: | ---: | ---: |
| 5 步训练 | 10.31 GiB | 12.79 GiB | 66.23 GiB |
| 1 批 Beam 3 生成 | 6.02 GiB | 12.06 GiB | 66.23 GiB |

5 步均只有主干的 `blocks.10`、`blocks.11` 和 `norm` 收到梯度，各组梯度范数有限且非零。主干新增 14,180,352 个可训练参数，全模型可训练参数从 195,643,527 增至 209,823,879。首步总损失 16.522335，与 B2 日志一致。测试通过，保留 batch size 18。

6 轮正式训练于 2026-12-17 在 GPU 7 独立启动，tmux 会话为 `promptmrg_b2_ft2_gpu7`。已核对正式运行与短测的视觉、DQ 和先验配置文件完全一致。第 20 步日志中主干与其余模块的学习率分别为 `9.95e-8` 和 `9.95e-7`，符合 0.1 倍预热设置。

- FT2　[训练日志](../results/promptmrg_rad_dino_b2_ft2_2026-12-17/longitudinal.log) · [配置](../results/promptmrg_rad_dino_b2_ft2_2026-12-17/longitudinal/visual_backbone_config.json) · [DQ 配置](../results/promptmrg_rad_dino_b2_ft2_2026-12-17/longitudinal/disease_query_config.json) · [最佳权重](../results/promptmrg_rad_dino_b2_ft2_2026-12-17/longitudinal/model_best.pth) · [指标](../results/promptmrg_rad_dino_b2_ft2_2026-12-17/longitudinal.best.json)
- FT2-10　[训练日志](../results/promptmrg_rad_dino_b2_ft2_ep10_2026-12-17/longitudinal.log) · [配置](../results/promptmrg_rad_dino_b2_ft2_ep10_2026-12-17/longitudinal/visual_backbone_config.json) · [DQ 配置](../results/promptmrg_rad_dino_b2_ft2_ep10_2026-12-17/longitudinal/disease_query_config.json) · [最佳权重](../results/promptmrg_rad_dino_b2_ft2_ep10_2026-12-17/longitudinal/model_best.pth) · [指标](../results/promptmrg_rad_dino_b2_ft2_ep10_2026-12-17/longitudinal.best.json)
