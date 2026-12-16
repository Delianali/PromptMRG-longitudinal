import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


DEFAULT_DISEASE_QUERY_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "num_queries": 18,
    "num_classes": 4,
    "d_model": 512,
    "nhead": 8,
    "num_layers": 2,
    "dim_feedforward": 2048,
    "dropout": 0.1,
    "patch_source": "native",
    "use_self_attn": True,
    "use_global_residual": True,
    "retrieval_fusion": "global_concat",
    "cls_head_type": "per_disease",
    "inject_to_decoder": False,
    "decoder_inject_scale": 1.0,
    "inject_to_prefix": False,
    "prefix_inject_scale": 0.1,
    "prefix_hard_dropout": 0.0,
    "prefix_dim": 768,
    "return_attn_weights": False,
    "aux_binary_head": False,
    "aux_binary_loss_weight": 1.0,
    "prompt_cross_attn_bias": False,
    "prompt_cross_attn_bias_layers": [0, 1, 2, 3],
    "prompt_cross_attn_bias_init_alpha": 0.5,
    "prompt_cross_attn_bias_detach": True,
    "prompt_cross_attn_bias_eps": 1e-6,
}

_VALID_PATCH_SOURCES = {"native", "compressed"}
_VALID_RETRIEVAL_FUSIONS = {"global_concat", "per_disease", "none"}
_VALID_CLS_HEAD_TYPES = {"per_disease", "shared"}


def str2bool(value: Any) -> bool:
    """Parse boolean CLI flags consistently."""
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value!r}")


def add_disease_query_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register optional Disease Query arguments on an ArgumentParser."""
    group = parser.add_argument_group("disease_query")
    group.add_argument(
        "--disease_query_config",
        type=str,
        default=None,
        help="Path to JSON config containing a disease_query section or flat dict.",
    )
    group.add_argument(
        "--enable_disease_query",
        type=str2bool,
        default=None,
        help="Whether to enable the Disease Query classification/slot head.",
    )
    group.add_argument(
        "--dq_patch_source",
        type=str,
        default=None,
        choices=sorted(_VALID_PATCH_SOURCES),
        help="Visual patch tokens queried by Disease Queries: native or compressed.",
    )
    group.add_argument(
        "--dq_num_layers",
        type=int,
        default=None,
        help="Number of DiseaseQueryLayer decoder blocks.",
    )
    group.add_argument(
        "--dq_d_model",
        type=int,
        default=None,
        help="Hidden dimension of Disease Query tokens.",
    )
    group.add_argument(
        "--dq_use_self_attn",
        type=str2bool,
        default=None,
        help="Whether Disease Queries self-attend to model disease co-occurrence.",
    )
    group.add_argument(
        "--dq_use_global_residual",
        type=str2bool,
        default=None,
        help="Whether to add projected global visual embedding residual to queries.",
    )
    group.add_argument(
        "--dq_retrieval_fusion",
        type=str,
        default=None,
        choices=sorted(_VALID_RETRIEVAL_FUSIONS),
        help="How retrieval memory is fused with Disease Queries.",
    )
    group.add_argument(
        "--dq_cls_head_type",
        type=str,
        default=None,
        choices=sorted(_VALID_CLS_HEAD_TYPES),
        help="Classification head sharing strategy: per_disease or shared.",
    )
    group.add_argument(
        "--dq_inject_to_decoder",
        type=str2bool,
        default=None,
        help="Whether to append projected Disease Query slots to text_decoder encoder_hidden_states.",
    )
    group.add_argument(
        "--dq_inject_to_prefix",
        type=str2bool,
        default=None,
        help="Whether to fuse projected Disease Query slots into the 18 decoder prefix token embeddings.",
    )
    group.add_argument(
        "--dq_prefix_hard_dropout",
        type=float,
        default=None,
        help="Training-time dropout rate for hard prompt token embeddings when inject_to_prefix is enabled.",
    )
    group.add_argument(
        "--dq_aux_binary_head",
        type=str2bool,
        default=None,
        help="Whether to use DiseaseQueryHead as a parallel auxiliary binary localization branch.",
    )
    group.add_argument(
        "--dq_aux_binary_loss_weight",
        type=float,
        default=None,
        help="Loss weight for auxiliary Disease Query binary BCE loss.",
    )
    group.add_argument(
        "--dq_prompt_cross_attn_bias",
        type=str2bool,
        default=None,
        help="Whether to inject Disease Query attention map log-prior bias into decoder prompt cross-attention.",
    )
    group.add_argument(
        "--dq_prompt_cross_attn_bias_init_alpha",
        type=float,
        default=None,
        help="Initial learnable scale alpha for prompt cross-attention region bias.",
    )
    group.add_argument(
        "--dq_prompt_cross_attn_bias_detach",
        type=str2bool,
        default=None,
        help="Whether to detach Disease Query attention maps before adding prompt cross-attention bias.",
    )
    return parser


def _merge_disease_query_section(cfg: Dict[str, Any], section: Dict[str, Any], config_path: str) -> None:
    if not isinstance(section, dict):
        raise ValueError(f"disease_query section must be a JSON object: {config_path}")
    for key, value in section.items():
        if key in cfg:
            cfg[key] = value
        else:
            raise ValueError(f"Unknown disease_query config key: {key!r}")


def resolve_disease_query_config(args: Optional[argparse.Namespace] = None) -> Dict[str, Any]:
    """Merge default Disease Query config, optional JSON config file, and explicit CLI overrides."""
    cfg = copy.deepcopy(DEFAULT_DISEASE_QUERY_CONFIG)

    dq_config_path = getattr(args, "disease_query_config", None) if args is not None else None
    vis_config_path = getattr(args, "visual_backbone_config", None) if args is not None else None

    if dq_config_path:
        with Path(dq_config_path).open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
        if not isinstance(raw, dict):
            raise ValueError(f"Disease Query config must be a JSON object: {dq_config_path}")
        section = raw.get("disease_query", raw)
        _merge_disease_query_section(cfg, section, dq_config_path)
    elif vis_config_path:
        with Path(vis_config_path).open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
        if not isinstance(raw, dict):
            raise ValueError(f"Visual backbone config must be a JSON object: {vis_config_path}")
        if "disease_query" in raw:
            _merge_disease_query_section(cfg, raw["disease_query"], vis_config_path)

    if args is not None:
        cli_to_cfg = {
            "enable_disease_query": "enabled",
            "dq_patch_source": "patch_source",
            "dq_num_layers": "num_layers",
            "dq_d_model": "d_model",
            "dq_use_self_attn": "use_self_attn",
            "dq_use_global_residual": "use_global_residual",
            "dq_retrieval_fusion": "retrieval_fusion",
            "dq_cls_head_type": "cls_head_type",
            "dq_inject_to_decoder": "inject_to_decoder",
            "dq_inject_to_prefix": "inject_to_prefix",
            "dq_prefix_hard_dropout": "prefix_hard_dropout",
            "dq_aux_binary_head": "aux_binary_head",
            "dq_aux_binary_loss_weight": "aux_binary_loss_weight",
            "dq_prompt_cross_attn_bias": "prompt_cross_attn_bias",
            "dq_prompt_cross_attn_bias_init_alpha": "prompt_cross_attn_bias_init_alpha",
            "dq_prompt_cross_attn_bias_detach": "prompt_cross_attn_bias_detach",
        }
        for arg_name, cfg_key in cli_to_cfg.items():
            value = getattr(args, arg_name, None)
            if value is not None:
                cfg[cfg_key] = value

    cfg["patch_source"] = str(cfg["patch_source"]).lower()
    cfg["retrieval_fusion"] = str(cfg["retrieval_fusion"]).lower()
    cfg["cls_head_type"] = str(cfg["cls_head_type"]).lower()

    if cfg["patch_source"] not in _VALID_PATCH_SOURCES:
        raise ValueError(
            f"Invalid patch_source: {cfg['patch_source']!r}. Expected one of {sorted(_VALID_PATCH_SOURCES)}."
        )
    if cfg["retrieval_fusion"] not in _VALID_RETRIEVAL_FUSIONS:
        raise ValueError(
            f"Invalid retrieval_fusion: {cfg['retrieval_fusion']!r}. Expected one of {sorted(_VALID_RETRIEVAL_FUSIONS)}."
        )
    if cfg["cls_head_type"] not in _VALID_CLS_HEAD_TYPES:
        raise ValueError(
            f"Invalid cls_head_type: {cfg['cls_head_type']!r}. Expected one of {sorted(_VALID_CLS_HEAD_TYPES)}."
        )
    if int(cfg["num_layers"]) < 1:
        raise ValueError(f"num_layers must be >= 1, got {cfg['num_layers']!r}.")
    if int(cfg["d_model"]) % int(cfg["nhead"]) != 0:
        raise ValueError(
            f"d_model ({cfg['d_model']}) must be divisible by nhead ({cfg['nhead']})."
        )
    if float(cfg["aux_binary_loss_weight"]) < 0.0:
        raise ValueError(
            f"aux_binary_loss_weight must be >= 0, got {cfg['aux_binary_loss_weight']!r}."
        )
    if float(cfg["prompt_cross_attn_bias_eps"]) <= 0.0:
        raise ValueError(
            f"prompt_cross_attn_bias_eps must be > 0, got {cfg['prompt_cross_attn_bias_eps']!r}."
        )
    bias_layers = cfg["prompt_cross_attn_bias_layers"]
    if not isinstance(bias_layers, list) or any(
        isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0 or layer_idx > 11
        for layer_idx in bias_layers
    ):
        raise ValueError(
            f"prompt_cross_attn_bias_layers must be a list of ints in [0, 11], got {bias_layers!r}."
        )

    return cfg


class DiseaseQueryLayer(nn.Module):
    """Pre-LN Transformer decoder block for Disease Query refinement."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        use_self_attn: bool = True,
    ) -> None:
        super().__init__()
        self.use_self_attn = bool(use_self_attn)
        if self.use_self_attn:
            self.ln1 = nn.LayerNorm(d_model)
            self.self_attn = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )
            self.drop1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.drop2 = nn.Dropout(dropout)

        self.ln3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, q: torch.Tensor, kv: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_self_attn:
            q_norm = self.ln1(q)
            self_out, _ = self.self_attn(q_norm, q_norm, q_norm, need_weights=False)
            q = q + self.drop1(self_out)

        q_norm = self.ln2(q)
        cross_out, attn_weights = self.cross_attn(
            q_norm,
            kv,
            kv,
            need_weights=True,
            average_attn_weights=True,
        )
        q = q + self.drop2(cross_out)
        q = q + self.ffn(self.ln3(q))
        return q, attn_weights


class DiseaseQueryHead(nn.Module):
    """Disease-centric query head operating on spatial visual patches and retrieval memory."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        vision_width: int = 2048,
        native_patch_dim: int = 768,
        retrieval_dim: int = 512,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.num_queries = int(cfg.get("num_queries", 18))
        self.num_classes = int(cfg.get("num_classes", 4))
        self.d_model = int(cfg.get("d_model", 512))
        self.nhead = int(cfg.get("nhead", 8))
        self.num_layers = int(cfg.get("num_layers", 2))
        self.dim_feedforward = int(cfg.get("dim_feedforward", 2048))
        self.dropout = float(cfg.get("dropout", 0.1))
        self.patch_source = str(cfg.get("patch_source", "native")).lower()
        self.use_self_attn = bool(cfg.get("use_self_attn", True))
        self.use_global_residual = bool(cfg.get("use_global_residual", True))
        self.retrieval_fusion = str(cfg.get("retrieval_fusion", "global_concat")).lower()
        self.cls_head_type = str(cfg.get("cls_head_type", "per_disease")).lower()
        self.inject_to_decoder = bool(cfg.get("inject_to_decoder", False))
        self.decoder_inject_scale = float(cfg.get("decoder_inject_scale", 1.0))
        self.inject_to_prefix = bool(cfg.get("inject_to_prefix", False))
        self.prefix_inject_scale = float(cfg.get("prefix_inject_scale", 0.1))
        self.prefix_hard_dropout = float(cfg.get("prefix_hard_dropout", 0.0))
        self.prefix_dim = int(cfg.get("prefix_dim", 768))
        self.aux_binary_head = bool(cfg.get("aux_binary_head", False))

        self.query_embed = nn.Parameter(
            torch.randn(1, self.num_queries, self.d_model) * 0.02
        )

        patch_in_dim = (
            native_patch_dim if self.patch_source == "native" else vision_width
        )
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(patch_in_dim),
            nn.Linear(patch_in_dim, self.d_model),
        )

        self.layers = nn.ModuleList(
            [
                DiseaseQueryLayer(
                    d_model=self.d_model,
                    nhead=self.nhead,
                    dim_feedforward=self.dim_feedforward,
                    dropout=self.dropout,
                    use_self_attn=self.use_self_attn,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

        if self.use_global_residual:
            self.global_proj = nn.Sequential(
                nn.LayerNorm(vision_width),
                nn.Linear(vision_width, self.d_model),
            )
        else:
            self.global_proj = None

        if self.retrieval_fusion == "global_concat":
            cls_in_dim = self.d_model + retrieval_dim
        elif self.retrieval_fusion == "per_disease":
            self.mem_proj = nn.Sequential(
                nn.LayerNorm(retrieval_dim),
                nn.Linear(retrieval_dim, self.d_model),
            )
            self.mem_q_norm = nn.LayerNorm(self.d_model)
            self.mem_cross_attn = nn.MultiheadAttention(
                self.d_model, self.nhead, dropout=self.dropout, batch_first=True
            )
            self.mem_out_norm = nn.LayerNorm(self.d_model)
            cls_in_dim = self.d_model
        elif self.retrieval_fusion == "none":
            cls_in_dim = self.d_model
        else:
            raise ValueError(f"Unsupported retrieval_fusion: {self.retrieval_fusion!r}")

        if self.aux_binary_head:
            if self.cls_head_type == "per_disease":
                self.bin_weight = nn.Parameter(
                    torch.empty(self.num_queries, cls_in_dim)
                )
                nn.init.normal_(self.bin_weight, std=0.001)
                self.bin_bias = nn.Parameter(torch.zeros(self.num_queries))
            elif self.cls_head_type == "shared":
                self.bin_linear = nn.Linear(cls_in_dim, 1)
                nn.init.normal_(self.bin_linear.weight, std=0.001)
                if self.bin_linear.bias is not None:
                    nn.init.constant_(self.bin_linear.bias, 0)
            else:
                raise ValueError(f"Unsupported cls_head_type: {self.cls_head_type!r}")
        elif self.cls_head_type == "per_disease":
            self.cls_weight = nn.Parameter(
                torch.empty(self.num_queries, cls_in_dim, self.num_classes)
            )
            nn.init.normal_(self.cls_weight, std=0.001)
            self.cls_bias = nn.Parameter(torch.zeros(self.num_queries, self.num_classes))
        elif self.cls_head_type == "shared":
            self.cls_linear = nn.Linear(cls_in_dim, self.num_classes)
            nn.init.normal_(self.cls_linear.weight, std=0.001)
            if self.cls_linear.bias is not None:
                nn.init.constant_(self.cls_linear.bias, 0)
        else:
            raise ValueError(f"Unsupported cls_head_type: {self.cls_head_type!r}")

        if self.inject_to_decoder:
            self.decoder_proj = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, vision_width),
            )
            self.decoder_gate = nn.Parameter(torch.tensor(self.decoder_inject_scale))
        else:
            self.decoder_proj = None
            self.decoder_gate = None

        if self.inject_to_prefix:
            self.prefix_proj = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.prefix_dim),
            )
            self.prefix_gate = nn.Parameter(torch.tensor(self.prefix_inject_scale))
        else:
            self.prefix_proj = None
            self.prefix_gate = None

        self.last_attn_weights: Optional[torch.Tensor] = None
        self.last_prefix_slots: Optional[torch.Tensor] = None

    def forward(
        self,
        image_embeds: torch.Tensor,
        avg_embeds: torch.Tensor,
        native_patches: Optional[torch.Tensor] = None,
        clip_memory: Optional[torch.Tensor] = None,
        global_memory: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.patch_source == "native":
            if native_patches is None:
                raise ValueError(
                    "DiseaseQueryHead configured with patch_source='native', "
                    "but native_patches is None. Ensure visual_encoder populates last_native_patches."
                )
            visual_tokens = native_patches
        else:
            visual_tokens = image_embeds

        batch_size = visual_tokens.size(0)
        kv = self.patch_proj(visual_tokens)
        q = self.query_embed.expand(batch_size, -1, -1)

        attn_weights = None
        for layer in self.layers:
            q, attn_weights = layer(q, kv)
        self.last_attn_weights = attn_weights

        q = self.final_norm(q)
        if self.global_proj is not None:
            q = q + self.global_proj(avg_embeds).unsqueeze(1)

        if self.retrieval_fusion == "global_concat":
            if global_memory is None:
                raise ValueError(
                    "DiseaseQueryHead configured with retrieval_fusion='global_concat', "
                    "but global_memory is None."
                )
            expanded_mem = global_memory.unsqueeze(1).expand(-1, self.num_queries, -1)
            cls_feat = torch.cat([q, expanded_mem], dim=-1)
        elif self.retrieval_fusion == "per_disease":
            if clip_memory is None:
                raise ValueError(
                    "DiseaseQueryHead configured with retrieval_fusion='per_disease', "
                    "but clip_memory is None."
                )
            mem_kv = self.mem_proj(clip_memory)
            mem_out, _ = self.mem_cross_attn(
                self.mem_q_norm(q), mem_kv, mem_kv, need_weights=False
            )
            q = self.mem_out_norm(q + mem_out)
            cls_feat = q
        else:
            cls_feat = q

        if self.aux_binary_head:
            if self.cls_head_type == "per_disease":
                preds = (
                    torch.einsum("bnd,nd->bn", cls_feat, self.bin_weight)
                    + self.bin_bias.unsqueeze(0)
                )
            else:
                preds = self.bin_linear(cls_feat).squeeze(-1)
        else:
            if self.cls_head_type == "per_disease":
                logits = (
                    torch.einsum("bnd,ndc->bnc", cls_feat, self.cls_weight)
                    + self.cls_bias.unsqueeze(0)
                )
            else:
                logits = self.cls_linear(cls_feat)
            preds = logits.transpose(1, 2).contiguous()

        disease_slots = None
        if self.decoder_proj is not None and self.decoder_gate is not None:
            disease_slots = self.decoder_proj(q) * self.decoder_gate

        if self.prefix_proj is not None and self.prefix_gate is not None:
            self.last_prefix_slots = self.prefix_proj(q) * self.prefix_gate
        else:
            self.last_prefix_slots = None

        return preds, disease_slots

    @staticmethod
    def compute_aux_binary_loss(
        bin_logits: torch.Tensor, cls_labels: torch.Tensor
    ) -> torch.Tensor:
        """Masked BCE loss over POS(1) and NEG(2) slots, ignoring BLA(0) and UNC(3)."""
        valid_mask = (cls_labels == 1) | (cls_labels == 2)
        if not valid_mask.any():
            return bin_logits.sum() * 0.0
        targets = (cls_labels == 1).to(dtype=bin_logits.dtype)
        return nn.functional.binary_cross_entropy_with_logits(
            bin_logits[valid_mask], targets[valid_mask]
        )
