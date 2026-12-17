# 2026-12-17 · B2-FT2 微调 RAD-DINO 最后两层

**实验问题**　在单期 DQ-E1 上，让分类损失和报告生成损失共同更新 RAD-DINO 的最后两层，能否减少阳性病种漏报并提高报告 CE-F1？

## 1. 动机

按 [B2 验证集逐例结果](../results/analysis_long_dq_val_2026-12-17/e0.jsonl)统计 737 例的前 13 个病种。以 CheXbert 对参考报告的标注为准，1,398 个阳性位点中有 440 个被 Prompt 预测为 `[BLA]`（31.47%）。这 440 个位点中，生成报告仅写出 14 个阳性。同期预测为 `[POS]` 的 924 个阳性位点中，生成报告写出了 841 个。

这种关联提示改善 Prompt 可能减少漏报，但报告是否提及病种也受书写习惯影响。用 B2-FT2 检验调整视觉特征是否有帮助。

## 2. 对照设计

沿用[单期基线 B2](./基线整理-2026-12-17.md) 的初始化，独立训练 6 轮。RAD-DINO 共 12 个 Transformer 块，按零起始编号解冻第 10、11 块和最终 LayerNorm。嵌入层及前 10 块保持冻结。DQ-E1 读取原生 patch，Decoder 读取压缩投影后的视觉特征，损失保持为 $\mathcal L_{\rm LM}+4\mathcal L_{\rm cls}$。

| 设置 | B2 | B2-FT2 |
| --- | --- | --- |
| RAD-DINO 主干 | 全冻结 | 末两块和最终 LayerNorm 可训练 |
| 主干学习率（预热起点 → 峰值 → 下限） | 无 | `5e-8 → 5e-6 → 5e-7` |
| 压缩层、投影、DQ-E1、Decoder 等 | `5e-7 → 5e-5 → 5e-6` | 同 B2 |
| 视觉主干前向 | BF16 自动混合精度 | 同 B2，解冻部分保留梯度 |

- 使用 Longitudinal-MIMIC 原划分（92,374 / 737 / 2,058），只读 518 × 518 当前片和 CLIP Top-21。训练用标注 Prompt，验证和测试用预测 Prompt。先验从 `base_probs_longitudinal.json` 开始，τ 为 1.0，沿用每轮验证后更新先验的规则，因此验证集并非完全独立。
- 单卡 batch size 18，随机种子 456789。AdamW 权重衰减 0.05，梯度范数上限 1.0，预热 2,000 步后沿用 B2 的余弦调度。Cross-Attention 学习率倍率 1×。Beam 3，生成长度 100–150。

## 3. 如何判断有效

按验证集报告 CE-F1 选模，报告同一轮的测试结果。[B2 第 6 轮](../results/promptmrg_rad_dino_dq_e1_long_base_probs_tau1.0_2026-12-16/longitudinal.log)的验证集 CE-F1 为 0.5050，测试集 CE-F1 为 0.5335、BLEU-4 为 0.1128。同步检查 CE 精确率和召回率，区分减少漏报和增加误报。用相同口径复查验证集前 14 个位置的 Prompt Example-F1（B2 为 0.5353）及前 13 个病种的阳性 → 未提及比例。

## 4. 显存测试与复现

在 GPU 7 上使用相同的启动参数，先对真实训练批次执行 5 步前向、反向、梯度裁剪和 AdamW 更新，再做一个验证批次的 Beam 3 生成。核对显存峰值、梯度与学习率。测试独立退出，不保存模型。通过后从初始权重启动正式训练。

```bash
run=scripts/run_promptmrg_rad_dino_base_probs.sh
out=results/promptmrg_rad_dino_b2_ft2_2026-12-17
prior=data/mimic_cxr/base_probs_longitudinal.json
BATCH_SIZE=18 MEMORY_PROBE_STEPS=5 bash "$run" 7 "${out}_probe" b2_ft2 "$prior" 1.0
BATCH_SIZE=18 bash "$run" 7 "$out" b2_ft2 "$prior" 1.0
```

[显存测试日志](../results/promptmrg_rad_dino_b2_ft2_2026-12-17_probe/longitudinal.log) · [正式训练日志](../results/promptmrg_rad_dino_b2_ft2_2026-12-17/longitudinal.log)

### GPU 7 实测

NVIDIA A100-SXM4-80GB，batch size 18。以下为 PyTorch 分阶段记录的显存峰值，预留量包含缓存。短测覆盖了 AdamW 状态初始化和验证生成，完整训练中不同长度报告的占用可能变化。

| 阶段 | 峰值已分配 | 峰值已预留 | 阶段结束时设备空闲 |
| --- | ---: | ---: | ---: |
| 5 步训练 | 10.31 GiB | 12.79 GiB | 66.23 GiB |
| 1 批 Beam 3 生成 | 6.02 GiB | 12.06 GiB | 66.23 GiB |

5 步均只有主干的 `blocks.10`、`blocks.11` 和 `norm` 收到梯度，各组梯度范数有限且非零。主干新增 14,180,352 个可训练参数，全模型可训练参数从 195,643,527 增至 209,823,879。首步总损失 16.522335，与 B2 日志一致。测试通过，保留 batch size 18。

正式训练于 2026-12-17 在 GPU 7 独立启动，tmux 会话为 `promptmrg_b2_ft2_gpu7`。已核对正式运行与短测的视觉、DQ 和先验配置文件完全一致。第 20 步日志中主干与其余模块的学习率分别为 `9.95e-8` 和 `9.95e-7`，符合 0.1 倍预热设置。
