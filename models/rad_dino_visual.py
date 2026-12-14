import argparse
import copy
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RAD_DINO_MEAN = (0.5307, 0.5307, 0.5307)
RAD_DINO_STD = (0.2583, 0.2583, 0.2583)

DEFAULT_VISUAL_BACKBONE_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "type": "resnet101",
    "model_name_or_path": "",
    "local_files_only": True,
    "image_size": 518,
    "grid_size": 14,
    "pool_mode": "conv",
    "output_width": 2048,
    "freeze_backbone": True,
    "unfreeze_last_n_layers": 0,
    "global_pool": "cls",
    "renormalize_from_imagenet": False,
    "use_bf16_for_frozen_backbone": True,
    "max_grad_norm": 1.0,
}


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


def add_visual_backbone_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register optional visual backbone arguments on an ArgumentParser."""
    group = parser.add_argument_group("visual_backbone")
    group.add_argument(
        "--visual_backbone_config",
        type=str,
        default=None,
        help="Path to JSON config containing a visual_backbone section or flat dict.",
    )
    group.add_argument(
        "--visual_backbone",
        type=str,
        default=None,
        choices=["resnet101", "rad_dino"],
        help="Quick switch for visual encoder; rad_dino enables the optional adapter.",
    )
    group.add_argument(
        "--rad_dino_path",
        type=str,
        default=None,
        help="Local directory or safetensors path for RAD-DINO weights.",
    )
    group.add_argument(
        "--visual_local_files_only",
        type=str2bool,
        default=None,
        help="Whether to restrict HF/local loading to local files only.",
    )
    group.add_argument(
        "--visual_image_size",
        type=int,
        default=None,
        help="Input image size for the optional visual encoder (separate from args.image_size).",
    )
    group.add_argument(
        "--visual_grid_size",
        type=int,
        default=None,
        help="Target spatial grid size (e.g. 14 -> 196 tokens).",
    )
    group.add_argument(
        "--visual_pool_mode",
        type=str,
        default=None,
        choices=["conv", "avg"],
        help="Spatial downsampling mode before adaptive pooling.",
    )
    group.add_argument(
        "--visual_output_width",
        type=int,
        default=None,
        help="Output feature width expected by downstream PromptMRG modules (default: 2048).",
    )
    group.add_argument(
        "--freeze_visual_backbone",
        type=str2bool,
        default=None,
        help="Whether to freeze the optional visual backbone parameters.",
    )
    group.add_argument(
        "--unfreeze_last_n_layers",
        type=int,
        default=None,
        help="Number of trailing transformer blocks (+ final norm) to unfreeze when freezing.",
    )
    group.add_argument(
        "--visual_global_pool",
        type=str,
        default=None,
        choices=["cls", "mean"],
        help="Global feature pooling strategy for RAD-DINO.",
    )
    group.add_argument(
        "--renormalize_from_imagenet",
        type=str2bool,
        default=None,
        help="Whether to renormalize ImageNet-normalized tensors to RAD-DINO statistics.",
    )
    group.add_argument(
        "--visual_use_bf16",
        type=str2bool,
        default=None,
        help="Whether to run frozen RAD-DINO backbone under CUDA BF16 autocast.",
    )
    group.add_argument(
        "--max_grad_norm",
        type=float,
        default=None,
        help="Global L2 gradient clipping norm (defaults to visual_backbone.max_grad_norm when enabled).",
    )
    return parser


def resolve_visual_backbone_config(
    args: Optional[argparse.Namespace] = None,
    *,
    allow_empty_model_path: bool = False,
) -> Dict[str, Any]:
    """Merge default visual config, optional JSON config file, and explicit CLI overrides."""
    cfg = copy.deepcopy(DEFAULT_VISUAL_BACKBONE_CONFIG)

    config_path = getattr(args, "visual_backbone_config", None) if args is not None else None
    if config_path:
        with Path(config_path).open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
        if not isinstance(raw, dict):
            raise ValueError(f"Visual backbone config must be a JSON object: {config_path}")
        section = raw.get("visual_backbone", raw)
        if not isinstance(section, dict):
            raise ValueError(f"visual_backbone section must be a JSON object: {config_path}")
        for key, value in section.items():
            if key in cfg:
                cfg[key] = value
            else:
                raise ValueError(f"Unknown visual_backbone config key: {key!r}")

    if args is not None:
        visual_backbone = getattr(args, "visual_backbone", None)
        if visual_backbone is not None:
            cfg["type"] = visual_backbone
            cfg["enabled"] = visual_backbone == "rad_dino"

        cli_to_cfg = {
            "rad_dino_path": "model_name_or_path",
            "visual_local_files_only": "local_files_only",
            "visual_image_size": "image_size",
            "visual_grid_size": "grid_size",
            "visual_pool_mode": "pool_mode",
            "visual_output_width": "output_width",
            "freeze_visual_backbone": "freeze_backbone",
            "unfreeze_last_n_layers": "unfreeze_last_n_layers",
            "visual_global_pool": "global_pool",
            "renormalize_from_imagenet": "renormalize_from_imagenet",
            "visual_use_bf16": "use_bf16_for_frozen_backbone",
            "max_grad_norm": "max_grad_norm",
        }
        for arg_name, cfg_key in cli_to_cfg.items():
            value = getattr(args, arg_name, None)
            if value is not None:
                cfg[cfg_key] = value

    if cfg["enabled"] and cfg["type"] == "rad_dino" and not allow_empty_model_path:
        if not str(cfg.get("model_name_or_path", "")).strip():
            raise ValueError(
                "visual_backbone is enabled with type='rad_dino', but 'model_name_or_path' "
                "is empty. Set --rad_dino_path or visual_backbone.model_name_or_path in JSON."
            )

    return cfg


class SpatialSubspaceCompressor(nn.Module):
    """Compress ViT spatial patch tokens from a 2D patch grid (e.g. 37x37) to grid_size x grid_size."""

    def __init__(self, in_dim: int = 768, grid_size: int = 14, pool_mode: str = "conv"):
        super().__init__()
        if pool_mode not in {"conv", "avg"}:
            raise ValueError(f"Unsupported pool_mode: {pool_mode!r}. Expected 'conv' or 'avg'.")
        self.in_dim = in_dim
        self.grid_size = grid_size
        self.pool_mode = pool_mode

        self.pre_norm = nn.LayerNorm(in_dim)
        if pool_mode == "conv":
            self.conv = nn.Conv2d(in_dim, in_dim, kernel_size=3, stride=2, padding=0)
            self.act = nn.GELU()
        else:
            self.conv = None
            self.act = None
        self.pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_patches, channels = x.shape
        height = math.isqrt(num_patches)
        if height * height != num_patches:
            raise ValueError(
                f"Expected square number of spatial patches, got {num_patches} tokens."
            )

        x = self.pre_norm(x)
        x = x.transpose(1, 2).reshape(batch_size, channels, height, height)
        if self.conv is not None:
            x = self.act(self.conv(x))
        x = self.pool(x)
        return x.flatten(2).transpose(1, 2).contiguous()


def _resolve_safetensors_path(model_name_or_path: str) -> Optional[Path]:
    """Return the local safetensors weight path if present, otherwise None."""
    if not model_name_or_path:
        return None
    path = Path(model_name_or_path)
    if path.is_file() and path.suffix == ".safetensors":
        return path
    if path.is_dir():
        candidate = path / "backbone_compatible.safetensors"
        if candidate.is_file():
            return candidate
    return None


def _load_timm_rad_dino_backbone(
    weight_path: Path, image_size: int
) -> Tuple[nn.Module, str, int, int]:
    """Load RAD-DINO weights into timm vit_base_patch14_dinov2.lvd142m."""
    import timm
    from safetensors.torch import load_file

    backbone = timm.create_model(
        "vit_base_patch14_dinov2.lvd142m",
        pretrained=False,
        img_size=image_size,
        dynamic_img_size=True,
    )
    state_dict = load_file(str(weight_path))
    if "mask_token" in state_dict and "mask_token" not in backbone.state_dict():
        state_dict.pop("mask_token")
    backbone.load_state_dict(state_dict, strict=True)

    hidden_dim = int(getattr(backbone, "embed_dim", 768))
    num_prefix = int(getattr(backbone, "num_prefix_tokens", 1))
    return backbone, "timm", hidden_dim, num_prefix


def _load_transformers_rad_dino_backbone(
    model_name_or_path: str, local_files_only: bool
) -> Tuple[nn.Module, str, int, int]:
    """Fallback loader using HuggingFace Transformers AutoModel."""
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(
        model_name_or_path, local_files_only=local_files_only
    )
    hidden_dim = int(backbone.config.hidden_size)
    num_prefix = 1 + int(getattr(backbone.config, "num_register_tokens", 0))
    return backbone, "transformers", hidden_dim, num_prefix


class RadDinoVisualAdapter(nn.Module):
    """RAD-DINO visual encoder adapter matching PromptMRG's (patch_features, global_feature) interface."""

    def __init__(
        self,
        visual_cfg: Dict[str, Any],
        backbone: Optional[nn.Module] = None,
        backend: Optional[str] = None,
        hidden_dim: Optional[int] = None,
        num_prefix_tokens: Optional[int] = None,
    ):
        super().__init__()
        self.cfg = dict(visual_cfg)
        self.image_size = int(self.cfg.get("image_size", 518))
        self.grid_size = int(self.cfg.get("grid_size", 14))
        self.pool_mode = str(self.cfg.get("pool_mode", "conv"))
        self.output_width = int(self.cfg.get("output_width", 2048))
        self.freeze_backbone = bool(self.cfg.get("freeze_backbone", True))
        self.unfreeze_last_n_layers = int(self.cfg.get("unfreeze_last_n_layers", 0))
        self.global_pool = str(self.cfg.get("global_pool", "cls"))
        self.renormalize_from_imagenet = bool(
            self.cfg.get("renormalize_from_imagenet", False)
        )
        self.use_bf16_for_frozen_backbone = bool(
            self.cfg.get("use_bf16_for_frozen_backbone", True)
        )

        if self.global_pool not in {"cls", "mean"}:
            raise ValueError(
                f"Unsupported global_pool: {self.global_pool!r}. Expected 'cls' or 'mean'."
            )

        if backbone is not None:
            self.backbone = backbone
            self.backend = backend or ("timm" if hasattr(backbone, "forward_features") else "transformers")
            if hidden_dim is None:
                hidden_dim = int(
                    getattr(backbone, "embed_dim", None)
                    or getattr(getattr(backbone, "config", None), "hidden_size", 768)
                )
            if num_prefix_tokens is None:
                if hasattr(backbone, "num_prefix_tokens"):
                    num_prefix_tokens = int(backbone.num_prefix_tokens)
                else:
                    cfg_obj = getattr(backbone, "config", None)
                    num_prefix_tokens = 1 + int(getattr(cfg_obj, "num_register_tokens", 0))
            self.hidden_dim = int(hidden_dim)
            self.num_prefix_tokens = int(num_prefix_tokens)
        else:
            model_name_or_path = str(self.cfg.get("model_name_or_path", "")).strip()
            local_files_only = bool(self.cfg.get("local_files_only", True))
            weight_path = _resolve_safetensors_path(model_name_or_path)
            if weight_path is not None:
                (
                    self.backbone,
                    self.backend,
                    self.hidden_dim,
                    self.num_prefix_tokens,
                ) = _load_timm_rad_dino_backbone(weight_path, self.image_size)
            else:
                if not model_name_or_path:
                    raise ValueError(
                        "RAD-DINO requires 'model_name_or_path' when backbone is not injected."
                    )
                (
                    self.backbone,
                    self.backend,
                    self.hidden_dim,
                    self.num_prefix_tokens,
                ) = _load_transformers_rad_dino_backbone(
                    model_name_or_path, local_files_only
                )

        self.compressor = SpatialSubspaceCompressor(
            in_dim=self.hidden_dim,
            grid_size=self.grid_size,
            pool_mode=self.pool_mode,
        )
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.output_width),
        )
        self.global_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.output_width),
        )

        self.register_buffer(
            "_imagenet_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_imagenet_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_rad_dino_mean",
            torch.tensor(RAD_DINO_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_rad_dino_std",
            torch.tensor(RAD_DINO_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        self.last_native_patches: Optional[torch.Tensor] = None
        self._is_backbone_fully_frozen = False
        self._configure_freezing()

    def _configure_freezing(self) -> None:
        if not self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = True
            self._is_backbone_fully_frozen = False
            return

        for param in self.backbone.parameters():
            param.requires_grad = False

        if self.unfreeze_last_n_layers > 0:
            blocks = None
            final_norm = None
            if hasattr(self.backbone, "blocks"):
                blocks = self.backbone.blocks
                final_norm = getattr(self.backbone, "norm", None)
            elif hasattr(self.backbone, "encoder") and hasattr(
                self.backbone.encoder, "layer"
            ):
                blocks = self.backbone.encoder.layer
                final_norm = getattr(self.backbone, "layernorm", None)

            if blocks is None:
                raise ValueError(
                    "Unable to locate transformer blocks on backbone for partial unfreezing."
                )

            for block in blocks[-self.unfreeze_last_n_layers :]:
                for param in block.parameters():
                    param.requires_grad = True
            if final_norm is not None:
                for param in final_norm.parameters():
                    param.requires_grad = True
            self._is_backbone_fully_frozen = False
        else:
            self._is_backbone_fully_frozen = True
            self.backbone.eval()

    def train(self, mode: bool = True) -> "RadDinoVisualAdapter":
        super().train(mode)
        if self._is_backbone_fully_frozen:
            self.backbone.eval()
        return self

    def _apply_renormalize(self, x: torch.Tensor) -> torch.Tensor:
        img_01 = x * self._imagenet_std.to(dtype=x.dtype) + self._imagenet_mean.to(
            dtype=x.dtype
        )
        return (img_01 - self._rad_dino_mean.to(dtype=x.dtype)) / self._rad_dino_std.to(
            dtype=x.dtype
        )

    def _forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
        use_bf16 = (
            self._is_backbone_fully_frozen
            and self.use_bf16_for_frozen_backbone
            and x.is_cuda
            and torch.cuda.is_bf16_supported()
        )
        grad_ctx = torch.no_grad() if self._is_backbone_fully_frozen else nullcontext()
        if use_bf16:
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16)
            else:
                amp_ctx = torch.cuda.amp.autocast(dtype=torch.bfloat16)
        else:
            amp_ctx = nullcontext()

        with grad_ctx:
            with amp_ctx:
                if self.backend == "timm":
                    hidden = self.backbone.forward_features(x)
                else:
                    outputs = self.backbone(pixel_values=x)
                    hidden = outputs.last_hidden_state
        return hidden

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.renormalize_from_imagenet:
            x = self._apply_renormalize(x)

        target_dtype = x.dtype if x.is_floating_point() else torch.float32
        hidden = self._forward_backbone(x)

        cls_token = hidden[:, 0].to(dtype=target_dtype)
        spatial_patches = hidden[:, self.num_prefix_tokens :].to(dtype=target_dtype)
        self.last_native_patches = spatial_patches

        compressed = self.compressor(spatial_patches)
        patch_features = self.patch_proj(compressed)

        if self.global_pool == "cls":
            global_in = cls_token
        else:
            global_in = spatial_patches.mean(dim=1)
        global_feature = self.global_proj(global_in)

        return patch_features, global_feature


def attach_rad_dino_visual(
    model: nn.Module,
    visual_cfg: Optional[Dict[str, Any]],
    backbone: Optional[nn.Module] = None,
    **adapter_kwargs: Any,
) -> nn.Module:
    """Attach RadDinoVisualAdapter to model.visual_encoder when enabled."""
    if not visual_cfg or not visual_cfg.get("enabled", False):
        return model

    model.visual_encoder = RadDinoVisualAdapter(
        visual_cfg=visual_cfg,
        backbone=backbone,
        **adapter_kwargs,
    )
    return model
