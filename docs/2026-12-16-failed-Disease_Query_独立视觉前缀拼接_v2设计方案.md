# Disease Query 独立视觉前缀拼接（DQ Prefix v2）实验设计方案

- **实验标识**：`rad_dino_dq_prefix_v2_concat`
- **记录日期**：2026-12-16
- **代码库与底座**：`PromptMRG` + `RAD-DINO (518×518)` + `bert-base-uncased` 12 层解码器
- **数据集与检索**：MIMIC-CXR `longitudinal`（train `92,374` / val `737` / test `2,058`），`retrieval_source = clip`，`clip_k = 21`
- **实验配置**：[rad_dino_dq_prefix_v2_concat.json](../configs/rad_dino_dq_prefix_v2_concat.json)

## 主实验结果（2026-12-17）

**Exp v2-1 判定为 `failed`。** 第七节要求测试集 CE-F1 和 BLEU-4 同时达标。CE-F1 为 **0.5326**，达到 0.5300 的要求。BLEU-4 为 **0.1114**，低于目标 0.1140。v2-2 和 v2-3 尚未验证。

将视觉特征单独放在硬 Prompt 后面后，报告中的疾病判断比 v1 更接近原始 DQ-E1 基线，CE-F1 从 0.4825 回升到 0.5326。但生成文本与参考报告的措辞重合度下降，BLEU-4 从 v1 的 0.1165 降到 0.1114，只比基线高 0.0011。

三组均训练 6 轮，按验证集 CE-F1 选取最佳轮次。下表为该轮在 MIMIC-CXR Longitudinal 测试集上的结果（2,058 例，Beam = 3）。

| 指标 | [DQ-E1 基线](../results/promptmrg_rad_dino_dq_ablation_2026-12-15/rad_dino_dq_e1_native_cls_longitudinal.best.json) | [Prefix v1](../results/promptmrg_rad_dino_dq_prefix_v1_2026-12-15/longitudinal.log) | [Prefix v2-1](../results/promptmrg_rad_dino_dq_prefix_v2_concat_2026-12-16/rad_dino_dq_prefix_v2_concat_longitudinal.best.json) |
| --- | ---: | ---: | ---: |
| 最佳轮次 | 6 | 5 | 5 |
| BLEU-1 | 0.3973 | 0.4058 | 0.3968 |
| BLEU-2 | 0.2400 | 0.2487 | 0.2406 |
| BLEU-3 | 0.1572 | 0.1648 | 0.1584 |
| **BLEU-4** | 0.1103 | 0.1165 | **0.1114** |
| METEOR | 0.1599 | 0.1601 | 0.1610 |
| ROUGE-L | 0.2725 | 0.2765 | 0.2727 |
| CE-P（精确率） | 0.5473 | 0.5193 | 0.5529 |
| CE-R（召回率） | 0.5829 | 0.5072 | 0.5726 |
| **CE-F1** | 0.5335 | 0.4825 | **0.5326** |

[v2-1 训练日志](../results/promptmrg_rad_dino_dq_prefix_v2_concat_2026-12-16/rad_dino_dq_prefix_v2_concat_longitudinal.log)中，第 5 轮的验证集 CE-F1 最高，为 0.5103。

---

## 一、 实验基本信息与基线锚点

本实验基于 `PromptMRG + RAD-DINO + DQ-E1` 底座，将 `DiseaseQueryHead` 聚合出的 18 个病种级细粒度视觉特征，以**独立视觉前缀拼接**的方式送入 BERT `text_decoder` 的 Self-Attention 通路，同时保持前端 18 个离散硬 Prompt 锚点完全纯净。

### 直接对照基线（MIMIC-CXR Longitudinal Test, N = 2,058, Beam = 3）

| 实验配置 | 视觉 / DQ 前缀处理 | Test BLEU-1 | Test BLEU-4 | Test ROUGE-L | Test CE-P | Test CE-R | **Test CE-F1** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PromptMRG + RAD-DINO` | 无 DQ | 0.3946 | 0.1082 | 0.2688 | 0.5278 | 0.5514 | 0.5090 |
| `DQ-E1`（上游替换分类） | 仅替换分类分支，不进 Decoder | 0.3973 | 0.1103 | 0.2725 | **0.5473** | **0.5829** | **0.5335** |
| `DQ-E1 + cross_lr5x` *(Ep5)* | 上游 DQ + Decoder Cross 5× LR | 0.4002 | 0.1146 | **0.2766** | 0.5360 | 0.5678 | 0.5211 |
| `DQ-E1 + cross_lr5x` *(Ep6)* | 上游 DQ + Decoder Cross 5× LR | 0.3971 | 0.1112 | 0.2727 | 0.5453 | 0.5827 | 0.5322 |
| `dq_prefix_v1` *(Ep5, 失败参照)* | 视觉相加覆盖硬 Prompt + `dropout=0.3` | **0.4058** | **0.1165** | 0.2765 | 0.5193 | 0.5072 | **0.4825 (-5.10)** |

---

## 二、 实验动机与 `v1` 失败复盘

### 1. `dq_prefix_v1` 的极端分裂现象
在前期实验 [rad_dino_dq_prefix_v1.json](../configs/rad_dino_dq_prefix_v1.json)（日志 [longitudinal.log](../results/promptmrg_rad_dino_dq_prefix_v1_2026-12-15/longitudinal.log)）中，将 18 个 DQ 特征投影后**直接逐位相加**到前端 18 个硬 Prompt 词嵌入上（`hard_prefix + prefix_visual_embeds`），并开启 `prefix_hard_dropout = 0.3`，得到极端分裂的结果：
- **NLG 冲到全部单期实验最高值**：Test `BLEU-4 = 0.1165`（比 `DQ-E1` 高 `+0.62` 点，比基线高 `+0.83` 点）、`BLEU-1 = 0.4058`、`ROUGE-L = 0.2765`；
- **临床准确率 `CE-F1` 暴跌**：从 `DQ-E1` 的 `0.5335` 跌至 `0.4825`（`-5.10` 点，召回率从 `0.5829` 跌至 `0.5072`）。

### 2. 机理拆解：为什么 `v1` 一半成功、一半暴跌？
1. **证实的正向结论**：BERT Decoder 后 4 层 Self-Attention 分配在前缀位置上的注意力超过 `55%`，远强于 `||ΔCross|| / ||H_self|| ≈ 8%` 的 Cross-Attention 通路。把细粒度视觉特征放进 Self-Attention 前端，Decoder 确实能高效利用并显著拉升文本生成质量。
2. **三个导致 `CE-F1` 暴跌的工程/结构原因**：
   - **`prefix_hard_dropout = 0.3` 拆毁了临床锚点**：与 `Prompt Masking (p=0.25)` 掉 `4.23` 点完全同源——训练期随机丢弃离散硬 Prompt 会迫使 Decoder 放弃对 `[POS]/[NEG]` 的严格遵循；
   - **逐位相加覆盖冲淡了离散边界**：连续视觉向量直接加在 `[POS]/[NEG]/[BLA]` 词嵌入上，破坏了离散语义锚点的清晰度；
   - **未对上游特征 `q` 做 `detach()`**：`loss_lm` 的上百词梯度顺着 `prefix_proj` 反传进 `DiseaseQueryHead`，与 `loss_cls` 争抢表征，削弱了上游分类分支本身的判别力。

### 3. `v2` 核心假设：硬软序列分离拼接 + 双阶段 Cross-Attention 联动
- **假设**：将“18 个纯净硬 Prompt”与“18 个 DQ 视觉 token”在**序列维拼成独立两段**（不相加、不做 `hard_dropout`、对 `q` 做 `detach()`），可以在 **100% 保住 `DQ-E1` 临床锚点与分类精度（`CE-F1 ≈ 0.533+`）** 的前提下，触发 Decoder 内部的两重正向联动：
  1. **位置 `19..36`（DQ 视觉 token）**：每一层先经 Self-Attention 读取对应硬 Prompt 状态，再用细粒度病种视觉特征去 **Cross-Attention query 196 个全图 patch**，完成多轮空间上下文精炼与侧别定位核对；
  2. **位置 `37+`（正文 token）**：先经 Self-Attention 同时读到纯净硬 Prompt 与全图精炼后的 DQ 视觉槽位，再带着清晰视觉线索在正文自己的 Cross-Attention 中精准寻址局部影像细节（`laterality` / 病灶位置）。

---

## 三、 核心模型架构设计

### 1. 序列拼接结构（不插入分隔符）
将 Decoder 输入序列从原本的 `[BOS] + 18 硬 Prompt + 正文` 扩展为**固定 37 位前缀**：

```text
位置:   0       1 .. 18           19 .. 36              37 .. L
内容: [BOS] | 18个纯净硬Prompt | 18个DQ视觉token | 正文 token ...
Loss:  -100 |      -100       |      -100       | 正常计算 loss_lm
Mask:    1  |     全 1        |     全 1        | 原 text.attention_mask
```

- **不加 `[SEP]` 分隔符**：[models/blip.py](../models/blip.py#L405) 将 `tokenizer.sep_token_id` 设为生成终止符 `eos_token_id`，前缀中严禁插入 `[SEP]`；两段长度严格恒定（`1 + 18 + 18 = 37`），BERT 绝对位置编码与下述槽位身份嵌入已足够明确区分边界。
- **`prefix_hard_dropout = 0.0`**：禁止对位置 `1..18` 的硬 Prompt 词嵌入施加任何 dropout 或遮蔽。

### 2. 上游梯度隔离（`q.detach()`）
在 [models/disease_query.py](../models/disease_query.py#L485-L538) 中，经过 `num_layers=2` 层 `DiseaseQueryLayer`、`final_norm` 与可选 `global_proj` 残差后得到 18 个病种视觉特征 $q \in \mathbb{R}^{B \times 18 \times 512}$。

送入前缀投影分支时，**仅在 `prefix_proj` 入口对 `q` 做 `detach()`**：
```python
q_prefix_in = q.detach() if self.prefix_detach_query else q
self.last_prefix_slots = self.prefix_proj(q_prefix_in) * self.prefix_gate + self.prefix_slot_embed
```
- **梯度流向边界**：
  - 上游 `DiseaseQueryLayer`、`patch_proj`、`query_embed`、`cls_weight/cls_bias` **只接收 `loss_cls` 梯度**，100% 锁定 `DQ-E1` 的高分类准确率；
  - 下游 `prefix_proj`、`prefix_gate`、`prefix_slot_embed` **正常接收 `loss_lm` 梯度**，专职将 512 维病种视觉特征映射为 BERT Decoder 可消费的 768 维前缀 token。

### 3. 投影层与尺度对齐
替换原有无激活的单层线性投影，改为带末尾 `LayerNorm` 的两层 MLP + 小初值标量门控，使输出向量范数锁定并与 BERT 词嵌入量级匹配：
```python
self.prefix_proj = nn.Sequential(
    nn.Linear(self.d_model, self.prefix_dim),   # 512 -> 768
    nn.GELU(),
    nn.Linear(self.prefix_dim, self.prefix_dim), # 768 -> 768
    nn.LayerNorm(self.prefix_dim),
)
self.prefix_gate = nn.Parameter(torch.tensor(self.prefix_inject_scale))  # 初值 0.1
```
- **`prefix_gate` 禁用 `weight_decay`（`0.0`）**，避免权重衰减将其压回 0。

### 4. 18 槽位语义身份嵌入（`prefix_slot_embed`）
为帮助 BERT Self-Attention 在 6 个 epoch 内快速建立“位置 `1+i`（硬 Prompt）↔ 位置 `19+i`（视觉槽位）↔ 正文病种词”的一一对应，引入可微调的槽位身份嵌入 `prefix_slot_embed` $\in \mathbb{R}^{1 \times 18 \times 768}$。

使用 `bert-base-uncased` 的 `word_embeddings` 对 18 个病种英文名称的 subword embedding 取平均作为初始值（设为 `nn.Parameter` 允许训练微调）：
- 其中 `0..13` 严格对齐 `CONDITIONS`（CheXpert 14 项）；
- `14..17` 采用 PromptMRG 原论文的 4 个辅助异常（`"Bone/Spine"` 去除斜杠写为 `"bone spine"`，避免 `/` 标点嵌入混入均值）：

```python
DISEASE_SLOT_NAMES_18 = [
    # 0..13: CheXpert 14 项（与 CONDITIONS 严格对齐）
    "enlarged cardiomediastinum",
    "cardiomegaly",
    "lung opacity",
    "lung lesion",
    "edema",
    "consolidation",
    "pneumonia",
    "atelectasis",
    "pneumothorax",
    "pleural effusion",
    "pleural other",
    "fracture",
    "support devices",
    "no finding",
    # 14..17: PromptMRG 原论文 4 个辅助异常
    "aorta",
    "bone spine",
    "hemidiaphragm",
    "lung volume",
]
```
*(注：初始化时按 `tokenizer.encode(name, add_special_tokens=False)` 取对应 `word_embeddings` 的均值写入 `prefix_slot_embed.data[0, i]`；无需额外引入 `modality_embed`，语义初始化本身已同时表达病种身份与视觉前缀槽位。)*

---

## 四、 代码改造落点与关键工程防坑

全部改动保持向后兼容：当 `prefix_inject_mode == "add"`（默认）时严格保持原有行为，不影响历史配置与 checkpoint。

### 1. [models/disease_query.py](../models/disease_query.py)
- **配置与 CLI 参数**（[L11-L39](../models/disease_query.py#L11-L39)、[L125-L135](../models/disease_query.py#L125-L135)、[L201-L263](../models/disease_query.py#L201-L263)）：
  - 新增 `prefix_inject_mode`: `"add"` | `"concat"`（默认 `"add"`），CLI `--dq_prefix_inject_mode`；
  - 新增 `prefix_detach_query`: `bool`（默认 `False`，v2 设为 `True`），CLI `--dq_prefix_detach_query`；
  - 新增 `prefix_slot_init`: `"bert_name"` | `"random"` | `"none"`（默认 `"none"`，v2 设为 `"bert_name"`），CLI `--dq_prefix_slot_init`；
  - `prefix_hard_dropout` 在 `concat` 模式下强制或配置为 `0.0`（可做参数校验防止误配）。
- **模块构造与初始化方法**（[L445-L456](../models/disease_query.py#L445-L456)）：
  - 当 `inject_to_prefix` 且 `prefix_inject_mode == "concat"` 时，构建上述带 `LayerNorm` 的两层 MLP `prefix_proj`，并定义 `self.prefix_slot_embed = nn.Parameter(torch.randn(1, self.num_queries, self.prefix_dim) * 0.02)`；
  - 新增 `init_prefix_slot_embed(self, tokenizer, word_embeddings)` 方法：在 `torch.no_grad()` 下用 `DISEASE_SLOT_NAMES_18` 对 `prefix_slot_embed` 进行均值初始化；
  - 在 `forward()`（[L534-L537](../models/disease_query.py#L534-L537)）中按 `prefix_detach_query` 与 `prefix_slot_embed` 计算 `self.last_prefix_slots`。

### 2. [models/blip.py](../models/blip.py)
- **`__init__` 阶段**（[L174-L186](../models/blip.py#L174-L186) 之后）：
  - 若 `self.use_disease_query` 且 `self.dq_inject_to_prefix` 且 `prefix_slot_init == "bert_name"`，调用 `self.disease_query.init_prefix_slot_embed(self.tokenizer, self.text_decoder.bert.embeddings.word_embeddings)`（注意必须在 `resize_token_embeddings` 之后执行，且只取原始英文词表 token）。
- **`forward()` 训练前向**（[L293-L335](../models/blip.py#L293-L335)）：
  - 当 `prefix_visual_embeds is not None` 且 `prefix_inject_mode == "concat"` 时：
    - 令 `n_hard = self.prompt_length`（即 `1 + 18 = 19`，含 `[BOS]` 和 18 个硬 Prompt），`n_vis = prefix_visual_embeds.size(1)`（`18`）；
    - `word_embeds = self.text_decoder.bert.embeddings.word_embeddings(text.input_ids)`；
    - 序列拼接：`inputs_embeds = torch.cat([word_embeds[:, :n_hard, :], prefix_visual_embeds, word_embeds[:, n_hard:, :]], dim=1)`；
    - `attention_mask` 拼接：在索引 `n_hard` 处插入 `torch.ones((B, n_vis), dtype=text.attention_mask.dtype, device=...)`；
    - `decoder_targets` 拼接：在索引 `n_hard` 处插入 `torch.full((B, n_vis), -100, dtype=decoder_targets.dtype, device=...)`，确保位置 `0..36` 的监督目标全为 `-100`，仅正文位置 `37+` 计入 `loss_lm`。
- **`generate()` 推理入口**（[L378-L415](../models/blip.py#L378-L415)）：
  - 将 `prefix_visual_embeds`（已按 `num_beams` 做 `repeat_interleave`）和 `prefix_inject_mode = "concat"` 传入 `model_kwargs`。
  - 注意检查 `outputs` 解码剥离前缀逻辑（[L412-L414](../models/blip.py#L412-L414)）：因为 `generate()` 传入的是长为 19 的 `input_ids`，且 Step 0 之后 `inputs_embeds` 不写入 `outputs`（`sequences` 只包含原始 `input_ids` 19 个 token + 新生成的正文 token），所以原有的 `caption[len(prompts[i]):]` 与 `min_length / max_new_tokens` 口径无需改变（务必在单元测试中验证）。

### 3. [models/med.py](../models/med.py) —— 最关键防坑点（`prepare_inputs_for_generation`）
在 [L1124-L1154](../models/med.py#L1124-L1154) 的 `prepare_inputs_for_generation` 中，HuggingFace `generate()` 会按初始 `input_ids` 长度（19）逐帧维护并递增 `attention_mask`（Step 0 为 19，Step 1 为 20，Step 2 为 21……），而不会自动计入 Step 0 插入的 18 个连续视觉 token：

- **Step 0（`past is None`）**：
  - `inputs_embeds = torch.cat([self.bert.embeddings.word_embeddings(input_ids), prefix_visual_embeds], dim=1)`（长度 `19 + 18 = 37`）；
  - `vis_mask = attention_mask.new_ones((attention_mask.size(0), n_vis))`；
  - `attention_mask = torch.cat([attention_mask, vis_mask], dim=1)`（长度 `37`）；
  - `input_ids = None`。
- **Step ≥ 1（`past is not None`）—— 极易遗漏的 Bug**：
  - `past_key_values` 的历史序列长度为 `37 + (step - 1)`，加上当前单步 `input_ids = input_ids[:, -1:]` 后总长为 `37 + step`；
  - 而框架传进来的 `attention_mask` 长度仅为 `19 + step`；
  - **必须在 `past is not None` 分支同样检查 `model_kwargs.get("prefix_inject_mode") == "concat"`，并在 `attention_mask` 对应前缀位置插入/拼接 `n_vis` 个 `1`**：`attention_mask = torch.cat([attention_mask[:, :19], vis_mask, attention_mask[:, 19:]], dim=1)`，使总长严格等于 `37 + step`！否则解码第 2 步就会报 `attention_mask` 与 `past_key_values` 维度不匹配，或把 KV cache 末尾的合法历史 token 错误 mask 掉。

### 4. [main_train.py](../main_train.py) 与训练日志
- 优化器参数分组中，对 `prefix_gate` 设置 **`weight_decay = 0.0`**（防止被衰减归零）；`prefix_proj` 与 `prefix_slot_embed` 建议默认沿用 `init_lr = 5e-5`（或通过可选倍率调节），并在每个 epoch 结束日志中打印 `prefix_gate` 的当前标量值及 `||prefix_proj(q)*gate||` 相对 `||prefix_slot_embed||` 的范数比，方便监控前缀视觉信号是否真正介入且未爆炸。

---

## 五、 配置文件示例与训练超参

新建配置文件 `configs/rad_dino_dq_prefix_v2_concat.json`：

```json
{
  "visual_backbone": {
    "enabled": true,
    "type": "rad_dino",
    "model_name_or_path": "./checkpoints/microsoft/rad-dino",
    "local_files_only": true,
    "image_size": 518,
    "grid_size": 14,
    "pool_mode": "conv",
    "output_width": 2048,
    "freeze_backbone": true,
    "unfreeze_last_n_layers": 0,
    "global_pool": "cls",
    "renormalize_from_imagenet": false,
    "use_bf16_for_frozen_backbone": true,
    "max_grad_norm": 1.0
  },
  "disease_query": {
    "enabled": true,
    "num_queries": 18,
    "num_classes": 4,
    "d_model": 512,
    "nhead": 8,
    "num_layers": 2,
    "dim_feedforward": 2048,
    "dropout": 0.1,
    "patch_source": "native",
    "use_self_attn": true,
    "use_global_residual": true,
    "retrieval_fusion": "global_concat",
    "cls_head_type": "per_disease",
    "inject_to_decoder": false,
    "decoder_inject_scale": 1.0,
    "inject_to_prefix": true,
    "prefix_inject_mode": "concat",
    "prefix_detach_query": true,
    "prefix_slot_init": "bert_name",
    "prefix_inject_scale": 0.1,
    "prefix_hard_dropout": 0.0,
    "prefix_dim": 768,
    "return_attn_weights": false
  }
}
```

### 训练超参（严格对齐 `DQ-E1` 基线）
- **基础超参**：`epochs = 6`，`batch_size = 18`，`init_lr = 5e-5`，`min_lr = 5e-6`，`warmup_lr = 5e-7`，`warmup_steps = 2000`，`weight_decay = 0.05`，`cls_weight = 4`，`clip_k = 21`，`retrieval_source = clip`，`monitor_metric = ce_f1`
- **推理配置**：`beam_size = 3`，`gen_min_len = 100`，`gen_max_len = 150`
- **两档 Cross-Attention 学习率策略**：
  1. **主实验（`cross_attn_lr_mult = 1.0`）**：与 `DQ-E1` 严格单变量对照；
  2. **进阶协同（`cross_attn_lr_mult = 5.0`）**：加速随机初始化 Cross-Attention 收敛，激活“位置 `19..36` DQ 视觉 token 去 query 全图 196 patch”的双阶段联动。

---

## 六、 消融实验矩阵与执行顺序

| 实验编号 | 注入方式 | `detach(q)` | `prefix_slot_embed` 初始化 | `hard_dropout` | `cross_attn_lr_mult` | 验证目的 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **DQ-E1（基线）** | 无 | — | — | — | `1.0` | 上游强分类基线（`CE-F1=0.5335, BLEU-4=0.1103`） |
| **v1（历史对照）** | `add` | ✗ | 无 | `0.3` | `1.0` | 历史失败参照（`BLEU-4=0.1165, CE-F1=0.4825`） |
| **Exp v2-1（主方案，`failed`）** | **`concat`** | **✓** | **`bert_name`** | **`0.0`** | `1.0` | CE-F1 达标，BLEU-4 未达标 |
| **Exp v2-2（协同增强）** | **`concat`** | **✓** | **`bert_name`** | **`0.0`** | **`5.0`** | 检验高 LR Cross-Attention 与 DQ 视觉前缀的叠加增益 |
| **Exp v2-3（按需消融）** | `concat` | `✗` 或 `random` | `random` / `bert_name` | `0.0` | `1.0` | 若 v2-1 某项不如预期，定位 `detach` 与语义初始化的贡献 |

---

## 七、 评测指标、单元测试与白盒验证计划

### 1. 单元测试（落地后、正式训练前必跑，放入 `tests/`）
1. **Target Mask 校验**：构造虚拟 batch 运行 `BLIP_Decoder.forward()`，断言 `decoder_targets[:, :37]` 全为 `-100`，正文部分未错位；
2. **`q.detach()` 梯度隔离校验**：仅对 `loss_lm` 反向传播，断言 `disease_query.layers`、`disease_query.patch_proj`、`disease_query.query_embed` 的梯度全部为 `None` 或全 `0`，同时 `disease_query.prefix_proj`、`prefix_gate`、`prefix_slot_embed` 均有非零梯度；
3. **生成期 `beam_size=1` 与 `beam_size=3` 校验**：调用 `model.generate(..., num_beams=1)` 与 `num_beams=3`，确认多步自回归时 `attention_mask` 与 `past_key_values` 无尺寸错误，且返回报告字符串已干净剥离 `prompts[i]`、不包含 `[BLA]/[POS]/[NEG]/[UNC]` 残留。

### 2. 端到端主评测与白盒诊断（Test N = 2,058, Beam = 3）
- **NLG 指标**：`BLEU-1..4`、`METEOR`、`ROUGE-L`；
- **临床准确率**：`CE-P`、`CE-R`、`CE-F1`（以及 Prompt 分支自身 14 病种预测 F1 核对是否与 `DQ-E1` 持平）；
- **空间侧别指标**：复用 `eval_inference_visual_probe.py` 测 `Laterality micro F1`（`left / right / bilateral`），检验“DQ 视觉前缀 query 全图 196 patch”是否提升了空间定位；
- **注意力白盒探针**：检查正文 token 的 Self-Attention 在位置 `1..18`（硬 Prompt）与 `19..36`（DQ 视觉前缀）之间的注意力占比，以及位置 `19..36` 在 Cross-Attention 上对 196 个 patch 的聚焦熵（是否呈现病种局部聚焦）。

### 3. 成功判据与向纵向平滑迁移
- **成功判据**：若 `Exp v2-1 / v2-2` 在 Test 集达成 **`CE-F1 >= 0.530`（接近或超过 `DQ-E1` 的 `0.5335`）且 `BLEU-4 >= 0.114`（显著高于 `DQ-E1` 的 `0.1103`、接近或超过 `v1` 的 `0.1165`）**，即证明“硬软分离视觉前缀拼接”同时兼得了高临床精度与高 NLG。
- **纵向平滑接口**：该结构可直接平移至纵向任务——保持位置 `1..18` 仍为双期 DQ 预测的 **Current 18 维纯净硬 Prompt**（不硬塞不确定性高的进展标签），将位置 `19..36` 替换为或追加双期 DQ 差分视觉 token `z_diff`，让 Decoder 通过最强的 Self-Attention 通路按需结合 Prior 报告上下文撰写纵向变化。
