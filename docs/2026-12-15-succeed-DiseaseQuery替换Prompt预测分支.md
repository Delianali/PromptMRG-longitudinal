# 2026-12-15 · Disease Query 替换 Prompt 预测分支实验记录（`DQ-E1`）

- **底座框架**：`PromptMRG + RAD-DINO (518×518)` + `CLIP` 检索（`clip_k=21`）
- **数据集**：MIMIC-CXR Longitudinal（Train `92,374` / Val `737` / Test `2,058`）
- **核心代码与配置**：[models/disease_query.py](../models/disease_query.py)、[models/blip.py](../models/blip.py)、[configs/rad_dino_dq_e1_native_cls.json](../configs/rad_dino_dq_e1_native_cls.json)

---

## 一、 实验设计（精简说明）

### 1. 动机与核心改动
原版 `PromptMRG` 使用视觉全局池化向量 `avg_embeds` 与检索全局特征 `hs` 直接线性分类 18 维 Prompt，空间局部病灶（如气胸、结节、导管尖端）在全局池化后容易被背景稀释。

**`DQ-E1`（`native_cls`）仅替换上游 Prompt 分类分支**，保持下游 18 维离散硬 Prompt 机制与 BERT Decoder 结构完全不变：
1. **原生高分辨率 Patch 读出**：用 18 个可学习 Disease Query（$d=512$），经 2 层 Pre-LN Transformer（Query 间 Self-Attention 建模病种共现 + 8 头 Cross-Attention）直接读取 RAD-DINO 冻结主干输出的**原生 patch（`37×37 = 1,369` 个 `768` 维 token）**；
2. **残差与检索融合**：对读出向量叠加全局视觉残差（`avg_embeds` 投影），并沿特征维拼接检索全局记忆 `global_memory`（`512` 维）；
3. **逐病种分类输出**：经逐病种独立线性头（`per_disease`）输出 `18 × 4`（`[BLA]/[POS]/[NEG]/[UNC]`）分类 logits，生成前端硬 Prompt。

### 2. 对照与消融变体
为定位最优接入形态，同步对照以下变体（均固定 `RAD-DINO` + `CLIP` 检索与相同训练超参）：
- **`DQ-E1`（主方案）**：原生 patch + Query Self-Attention + 全局检索拼接，仅替换上游 Prompt 分类（`inject_to_decoder=False`）；
- **`DQ-E2`（`native_dec`）**：在 `E1` 基础上将 18 个投影后的 Disease Slot 额外拼接到 Decoder Cross-Attention 的 `encoder_hidden_states` 末尾；
- **`DQ-E3`（`compressed_cls`）**：将 DQ 读取对象从原生 `1,369` patch 改为压缩后的 `196` patch；
- **`DQ-E4a`（`noself_cls`）**：去掉 Query 间 Self-Attention，关闭显式病种共现交互；
- **`DQ-E4b`（`per_disease_ret`）**：将检索融合由全局拼接改为 18 个 Query 直接对 `clip_memory` 做 Cross-Attention；
- **`dq_attn_bias_v1`**：保留原线性 `cls_head`，将压缩 patch DQ 的注意力图作为 log-prior 偏置注入 Decoder 前 4 层 Cross-Attention。

---

## 二、 实验结果对比（MIMIC-CXR Longitudinal）

### 1. 端到端生成指标对比（Val N = 737 / Test N = 2,058，Beam = 3）

| 实验配置 | Best Ep | Val CE-F1 | Test B1 | Test B2 | Test B3 | Test B4 | METEOR | ROUGE-L | **CE-P** | **CE-R** | **Test CE-F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PromptMRG + RAD-DINO`（基线） | 5 | 0.4800 | 0.3946 | 0.2384 | 0.1557 | 0.1082 | 0.1580 | 0.2688 | 0.5278 | 0.5514 | 0.5090 |
| **`DQ-E1` (`native_cls`)** | 6 | 0.5021 | 0.3973 | 0.2400 | 0.1572 | 0.1103 | 0.1599 | 0.2725 | **0.5473** | **0.5829** | **0.5335 (+2.45)** |
| `DQ-E2` (`native_dec`) | 3 | **0.5141** | 0.3914 | 0.2350 | 0.1528 | 0.1066 | 0.1561 | 0.2688 | 0.5384 | 0.5568 | 0.5157 (+0.67) |
| `DQ-E3` (`compressed_cls`) | 5 | 0.5045 | 0.3955 | 0.2388 | 0.1561 | 0.1091 | 0.1582 | 0.2710 | 0.5344 | 0.5732 | 0.5224 (+1.34) |
| `DQ-E4a` (`noself_cls`) | 5 | 0.5079 | 0.3974 | 0.2415 | **0.1594** | **0.1121** | 0.1591 | 0.2725 | 0.5385 | 0.5599 | 0.5179 (+0.89) |
| `DQ-E4b` (`per_disease_ret`) | 5 | 0.5114 | **0.3987** | **0.2424** | 0.1591 | 0.1110 | **0.1610** | **0.2732** | 0.5328 | 0.5662 | 0.5187 (+0.97) |
| `dq_attn_bias_v1` | 6 | 0.4911 | 0.3930 | 0.2366 | 0.1544 | 0.1076 | 0.1576 | 0.2674 | 0.5335 | 0.5466 | 0.5098 (+0.08) |

### 2. 上游 Prompt 分类端 14 病种 F1 对比（Test N = 2,058）

评测 `_encode_and_classify` 输出的 `[POS]` 分类表现（基线 vs `DQ-E1`）：
- **14 病种汇总**：`Micro-F1`: `0.6047 → 0.6305 (+2.58)` ｜ `Macro-F1`: `0.3978 → 0.4376 (+3.98)` ｜ `Example-F1`: `0.5233 → 0.5579 (+3.46)`

| 索引 | 病种（CheXpert） | Test 阳性数 | 基线 Prompt F1 | **DQ-E1 P** | **DQ-E1 R** | **DQ-E1 F1** | **ΔF1** |
| :---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `enlarged cardiomediastinum` | 173 | 0.1406 | 0.1642 | 0.2601 | **0.2013** | **+0.0608** |
| 1 | `cardiomegaly` | 754 | 0.6923 | 0.6379 | 0.8037 | **0.7113** | **+0.0190** |
| 2 | `lung opacity` | 793 | 0.5898 | 0.6082 | 0.6520 | **0.6293** | **+0.0396** |
| 3 | `lung lesion` | 117 | 0.1032 | 0.3000 | 0.1795 | **0.2246** | **+0.1214** |
| 4 | `edema` | 373 | **0.5576** | 0.5055 | 0.6139 | 0.5545 | -0.0031 |
| 5 | `consolidation` | 104 | 0.2174 | 0.3600 | 0.1731 | **0.2338** | **+0.0164** |
| 6 | `pneumonia` | 100 | 0.2514 | 0.3582 | 0.2400 | **0.2874** | **+0.0361** |
| 7 | `atelectasis` | 568 | 0.5397 | 0.4592 | 0.7324 | **0.5645** | **+0.0248** |
| 8 | `pneumothorax` | 57 | 0.2588 | 0.3679 | 0.6842 | **0.4785** | **+0.2197** |
| 9 | `pleural effusion` | 736 | 0.7481 | 0.6966 | 0.8329 | **0.7587** | **+0.0106** |
| 10 | `pleural other` | 62 | **0.1239** | 0.1905 | 0.0645 | 0.0964 | -0.0275 |
| 11 | `fracture` | 88 | 0.1594 | 0.2188 | 0.1591 | **0.1842** | **+0.0248** |
| 12 | `support devices` | 880 | 0.8075 | 0.8202 | 0.8864 | **0.8520** | **+0.0445** |
| 13 | `no finding` | 131 | **0.3790** | 0.3981 | 0.3130 | 0.3504 | -0.0286 |

---

## 三、 核心结论

1. **只替换上游 Prompt 分支收益最大且最干净**：`DQ-E1` 将 Prompt 端 `Example-F1` 提升 `+3.46` 至 `0.5579`，并稳定转化为报告 `CE-F1` **`+2.45`**（`0.5090 → 0.5335`），同时所有 NLG 指标同步微涨（`BLEU-4: 0.1082 → 0.1103`、`ROUGE-L: 0.2688 → 0.2725`）。
2. **原生高分辨率 + Query 共现建模缺一不可**：改读压缩 patch（`E3` 降至 `0.5224`）或去掉 Query Self-Attention（`E4a` 降至 `0.5179`）均明显弱于 `E1`；在 `37×37` 原生网格上，局部/小目标病灶获益最大（`pneumothorax +21.97`、`lung lesion +12.14`、`enlarged cardiomediastinum +6.08`、`support devices +4.45`）。
3. **不宜将 DQ 直接硬塞进单路 Decoder Cross-Attention**：`DQ-E2`（Test `CE-F1 = 0.5157`，`BLEU-4 = 0.1066`）与 `dq_attn_bias_v1`（`0.5098`）均说明，把 18 个病种 slot 混入当前 196 patch 或强加注意力偏置会干扰解码器原本的空间注意力与生成流畅度。
4. **后续增量空间**：`DQ-E1` 仍受限于单期设定与弱 `CLIP` 全局记忆——高频病种偏高召回、低精度，尾部病种（`fracture`、`pleural other`、`lung lesion`）绝对 F1 仍低，需要通过**纵向双期历史引导**与**无泄露医学 kNN 软标签先验**进一步突破。
