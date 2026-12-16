#!/usr/bin/env python3
"""Layer-by-layer diagnostic of Prompt Query -> Visual Cross-Attention depth on PromptMRG."""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import BertTokenizer

REVTAF_ROOT = Path("/data4/chm/REVTAF")
PROMPTMRG_ROOT = Path("/data4/chm/PromptMRG")

DISEASE_WORDS = [
    "effusion", "effusions", "cardiomegaly", "enlarged", "edema", "atelectasis",
    "pneumothorax", "consolidation", "opacity", "opacities", "opacification",
    "pneumonia", "fracture", "fractures", "infiltrate", "infiltrates",
    "congestion", "pleural", "pulmonary", "cardiomediastinal", "lesion",
    "nodule", "mass", "catheter", "picc", "tube", "wires", "pacemaker", "device", "devices",
]

LATERALITY_WORDS = [
    "left", "right", "bilateral", "bilaterally", "upper", "middle", "lower",
    "lobe", "lobes", "base", "bases", "basilar", "apical", "apex",
    "retrocardiac", "perihilar", "hilar", "hemithorax", "lung", "lungs", "side", "sided",
]

TEMPORAL_WORDS = [
    "improved", "improving", "improvement", "decreased", "decreasing", "smaller",
    "resolved", "resolving", "resolution", "cleared", "clearing", "less", "diminished",
    "worsened", "worsening", "increased", "increasing", "larger", "new", "newly",
    "developing", "progressed", "progression", "unchanged", "stable", "persistent",
    "persists", "persisting", "redemonstrated", "continued", "continues", "remains",
    "interval", "prior", "previous", "compared", "comparison", "since", "earlier",
]


def _build_token_buckets(tokenizer: BertTokenizer) -> Dict[str, torch.Tensor]:
    vocab = tokenizer.get_vocab()
    vocab_size = len(tokenizer)

    def _mask_for_words(words: Sequence[str]) -> torch.Tensor:
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        for word in words:
            ids = tokenizer.encode(word, add_special_tokens=False)
            for tid in ids:
                if 0 <= tid < vocab_size:
                    mask[tid] = True
            if word in vocab:
                mask[vocab[word]] = True
        return mask

    return {
        "disease": _mask_for_words(DISEASE_WORDS),
        "laterality": _mask_for_words(LATERALITY_WORDS),
        "temporal": _mask_for_words(TEMPORAL_WORDS),
    }


class CrossAttnController:
    """Capture per-layer activations and optionally intervene on cross-attention inputs/outputs."""

    def __init__(self, text_decoder: torch.nn.Module):
        self.layers = text_decoder.bert.encoder.layer
        self.num_layers = len(self.layers)
        self.handles: List[Any] = []

        self.capture_activations = False
        self.delta_self: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.h_after_self: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.delta_cross: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.cross_attn: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.h_layer_out: List[Optional[torch.Tensor]] = [None] * self.num_layers

        # Intervention state
        # mode in {None, "layer_mask", "swap_prompt_only", "swap_body_only"}
        self.mode: Optional[str] = None
        self.layer_use_swap: List[bool] = [False] * self.num_layers
        self.swapped_encoder_hidden_states: Optional[torch.Tensor] = None
        self._in_hook: List[bool] = [False] * self.num_layers

        for idx, layer in enumerate(self.layers):
            self.handles.append(
                layer.attention.output.dense.register_forward_hook(self._make_dense_hook(self.delta_self, idx))
            )
            self.handles.append(
                layer.attention.register_forward_hook(self._make_tuple0_hook(self.h_after_self, idx))
            )
            self.handles.append(
                layer.crossattention.output.dense.register_forward_hook(self._make_cross_dense_hook(idx))
            )
            self.handles.append(
                layer.crossattention.self.register_forward_hook(self._make_probs_hook(idx))
            )
            self.handles.append(
                layer.register_forward_hook(self._make_tuple0_hook(self.h_layer_out, idx))
            )
            self.handles.append(
                layer.crossattention.register_forward_pre_hook(self._make_cross_pre_hook(idx))
            )
            self.handles.append(
                layer.crossattention.register_forward_hook(self._make_cross_post_hook(idx))
            )

    def _make_dense_hook(self, storage: List[Optional[torch.Tensor]], idx: int):
        def _hook(_mod, _inp, out):
            if self.capture_activations and not self._in_hook[idx]:
                storage[idx] = out.detach()
        return _hook

    def _make_cross_dense_hook(self, idx: int):
        ca_out = self.layers[idx].crossattention.output

        def _hook(_mod, _inp, out):
            if self.capture_activations and not self._in_hook[idx]:
                val = out.detach()
                if getattr(ca_out, "use_cross_norm_gate", False):
                    gate = ca_out.get_cross_norm_gate_value().detach().to(dtype=val.dtype, device=val.device)
                    val = gate * ca_out.cross_norm_gate_ln(val)
                self.delta_cross[idx] = val
        return _hook

    def _make_tuple0_hook(self, storage: List[Optional[torch.Tensor]], idx: int):
        def _hook(_mod, _inp, out):
            if self.capture_activations and not self._in_hook[idx]:
                storage[idx] = out[0].detach()
        return _hook

    def _make_probs_hook(self, idx: int):
        def _hook(_mod, _inp, out):
            if self.capture_activations and not self._in_hook[idx]:
                self.cross_attn[idx] = out[1].detach() if len(out) >= 3 else None
        return _hook

    def _make_cross_pre_hook(self, idx: int):
        def _pre_hook(_mod, args):
            if self._in_hook[idx] or self.mode != "layer_mask":
                return None
            if self.layer_use_swap[idx] and self.swapped_encoder_hidden_states is not None:
                args_list = list(args)
                args_list[3] = self.swapped_encoder_hidden_states
                return tuple(args_list)
            return None
        return _pre_hook

    def _make_cross_post_hook(self, idx: int):
        def _post_hook(mod, args, out):
            if self._in_hook[idx]:
                return None
            if self.mode not in ("swap_prompt_only", "swap_body_only"):
                return None
            assert self.swapped_encoder_hidden_states is not None
            self._in_hook[idx] = True
            try:
                swap_out = mod(
                    args[0],
                    args[1],
                    args[2],
                    self.swapped_encoder_hidden_states,
                    args[4],
                    output_attentions=False,
                )
            finally:
                self._in_hook[idx] = False
            mixed = out[0].clone()
            if self.mode == "swap_prompt_only":
                mixed[:, :19, :] = swap_out[0][:, :19, :]
            else:
                mixed[:, 19:, :] = swap_out[0][:, 19:, :]
            return (mixed,) + out[1:]
        return _post_hook

    def clear_activations(self) -> None:
        for idx in range(self.num_layers):
            self.delta_self[idx] = None
            self.h_after_self[idx] = None
            self.delta_cross[idx] = None
            self.cross_attn[idx] = None
            self.h_layer_out[idx] = None

    def reset_intervention(self) -> None:
        self.mode = None
        self.layer_use_swap = [False] * self.num_layers
        self.swapped_encoder_hidden_states = None

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


class LayerMetricAccumulator:
    """Accumulate per-layer sums cleanly on CPU."""

    def __init__(self, num_layers: int, groups: Sequence[str], keys: Sequence[str]):
        self.num_layers = num_layers
        self.groups = tuple(groups)
        self.keys = tuple(keys)
        self.counts: Dict[str, int] = {g: 0 for g in self.groups}
        self.sums: Dict[str, Dict[str, np.ndarray]] = {
            g: {k: np.zeros(num_layers, dtype=np.float64) for k in self.keys}
            for g in self.groups
        }

    def update(self, group: str, layer_idx: int, values: Dict[str, torch.Tensor]) -> None:
        n = int(next(iter(values.values())).numel())
        if n == 0:
            return
        if layer_idx == 0:
            self.counts[group] += n
        for k in self.keys:
            self.sums[group][k][layer_idx] += float(values[k].sum().item())

    def summarize(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for g in self.groups:
            cnt = max(1, self.counts[g])
            per_layer = {k: (self.sums[g][k] / cnt).tolist() for k in self.keys}
            overall = {k: float(np.mean(per_layer[k])) for k in self.keys}
            bands = {
                "early_0_3": {k: float(np.mean(per_layer[k][0:4])) for k in self.keys},
                "mid_4_7": {k: float(np.mean(per_layer[k][4:8])) for k in self.keys},
                "late_8_11": {k: float(np.mean(per_layer[k][8:12])) for k in self.keys},
            }
            out[g] = {
                "count": self.counts[g],
                "overall_mean": overall,
                "layer_bands": bands,
                "per_layer": per_layer,
            }
        return out


class NllAccumulator:
    """Accumulate NLL across conditions and token buckets."""

    def __init__(self, conditions: Sequence[str]):
        self.buckets = ("all_body", "body_after_first", "disease", "laterality", "temporal", "other")
        self.conditions = tuple(conditions)
        self.counts: Dict[str, int] = {b: 0 for b in self.buckets}
        self.sums: Dict[str, Dict[str, float]] = {
            c: {b: 0.0 for b in self.buckets} for c in self.conditions
        }
        self._counted_once = False

    def register_counts(self, bucket_masks: Dict[str, torch.Tensor]) -> None:
        for b in self.buckets:
            self.counts[b] += int(bucket_masks[b].sum().item())

    def update(self, condition: str, losses: torch.Tensor, bucket_masks: Dict[str, torch.Tensor]) -> None:
        for b in self.buckets:
            m = bucket_masks[b]
            if m.any():
                self.sums[condition][b] += float(losses[m].sum().item())

    def summarize(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"token_counts": dict(self.counts), "conditions": {}}
        for c in self.conditions:
            out["conditions"][c] = {
                b: self.sums[c][b] / max(1, self.counts[b]) for b in self.buckets
            }
        return out


def _compute_nll(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    bsz = target_ids.size(0)
    shift_logits = logits[:, 18:-1, :].float()
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        target_ids.reshape(-1),
        reduction="none",
    ).view(bsz, -1)


def _capture_layers(ctrl: CrossAttnController) -> Dict[str, List[torch.Tensor]]:
    return {
        "delta_cross": [t.float() for t in ctrl.delta_cross],
        "h_layer_out": [t.float() for t in ctrl.h_layer_out],
    }


@torch.inference_mode()
def main() -> None:
    os.chdir(PROMPTMRG_ROOT)
    sys.path.insert(0, str(PROMPTMRG_ROOT))

    from dataset import build_visual_transforms
    from dataset.medical_dataset import SCORES, generation_eval, load_clip_features
    from models.blip import blip_decoder
    from models.rad_dino_visual import add_visual_backbone_args, resolve_visual_backbone_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROMPTMRG_ROOT / "results/promptmrg_baselines_2026-12-03/longitudinal/model_best.pth",
    )
    parser.add_argument(
        "--ann_path",
        type=Path,
        default=REVTAF_ROOT / "data/mimic_cxr/annotations/mimic_annotation_promptmrg_longitudinal.json",
    )
    parser.add_argument(
        "--image_dir",
        type=Path,
        default=REVTAF_ROOT / "data/mimic_cxr/images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROMPTMRG_ROOT / "results/analysis_prompt_cross_attn_depth_2026-12-14/summary.json",
    )
    add_visual_backbone_args(parser)
    args = parser.parse_args()
    visual_cfg = resolve_visual_backbone_config(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(456789)
    np.random.seed(456789)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})
    tokenizer.add_tokens(["[BLA]", "[POS]", "[NEG]", "[UNC]"])

    image_size = int(visual_cfg.get("image_size", 518)) if visual_cfg.get("enabled", False) else 224
    model_args = argparse.Namespace(
        image_size=image_size,
        clip_k=21,
        retrieval_source="clip",
        clip_features_path=None,
    )
    gate_cfg_path = args.checkpoint.parent / "cross_norm_gate_config.json"
    if gate_cfg_path.is_file():
        gate_cfg = json.loads(gate_cfg_path.read_text(encoding="utf-8"))
        for k in (
            "cross_norm_gate",
            "cross_norm_gate_min",
            "cross_norm_gate_max",
            "cross_norm_gate_init",
            "cross_norm_gate_layers",
        ):
            if k in gate_cfg:
                setattr(model_args, k, gate_cfg[k])
        print(f"[depth_diag] loaded cross_norm_gate config from {gate_cfg_path}", flush=True)

    _, transform_test = build_visual_transforms(model_args, visual_cfg)

    shared_clip_features = load_clip_features("clip", None)
    eval_ds = generation_eval(
        transform_test,
        str(args.image_dir),
        str(args.ann_path),
        tokenizer,
        split=args.split,
        dataset="mimic_cxr",
        args=model_args,
        shared_clip_features=shared_clip_features,
    )
    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
    )

    prompt_temp = " ".join(["[BLA]"] * 18) + " "
    model = blip_decoder(
        model_args,
        tokenizer,
        image_size=model_args.image_size,
        prompt=prompt_temp,
        visual_cfg=visual_cfg,
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    print(f"[depth_diag] loaded {args.checkpoint} on {device} (split={args.split}, n={len(eval_ds)})", flush=True)

    t0 = time.monotonic()
    ctrl = CrossAttnController(model.text_decoder)
    num_layers = ctrl.num_layers

    exp1_groups = ("prompt_all", "prompt_pos", "prompt_neg", "prompt_bla", "body_all")
    exp1_keys = (
        "norm_delta_self",
        "norm_delta_cross",
        "norm_h_after_self",
        "cross_over_self_ratio",
        "cross_over_h_ratio",
        "cross_entropy_norm",
        "cross_top1",
        "cross_top5",
        "cross_top10",
    )
    exp1_acc = LayerMetricAccumulator(num_layers, exp1_groups, exp1_keys)

    exp2_groups = ("prompt_all", "prompt_pos", "prompt_bla", "body_all")
    exp2_keys = (
        "delta_cross_swap_l2",
        "delta_cross_swap_rel_l2",
        "delta_cross_swap_cos",
        "delta_cross_zero_rel_l2",
        "h_swap_l2",
        "h_swap_rel_l2",
        "h_swap_cos",
        "h_zero_rel_l2",
    )
    exp2_acc = LayerMetricAccumulator(num_layers, exp2_groups, exp2_keys)

    prefix_conds = [f"prefix_real_{k}" for k in range(num_layers + 1)]
    band_conds = ["swap_early_0_3", "swap_mid_4_7", "swap_late_8_11"]
    path_conds = ["swap_prompt_only", "swap_body_only"]
    ref_conds = ["zero_all", "swap_prompt_tokens"]
    all_nll_conds = prefix_conds + band_conds + path_conds + ref_conds
    exp3_acc = NllAccumulator(all_nll_conds)

    token_buckets = _build_token_buckets(tokenizer)
    disease_mask_vocab = token_buckets["disease"].to(device)
    laterality_mask_vocab = token_buckets["laterality"].to(device)
    temporal_mask_vocab = token_buckets["temporal"].to(device)

    pad_id = tokenizer.pad_token_id
    sep_id = tokenizer.sep_token_id
    bos_id = tokenizer.bos_token_id
    score_token_ids = [tokenizer.encode(s, add_special_tokens=False)[0] for s in SCORES]
    pos_id = score_token_ids[1]
    neg_id = score_token_ids[2]
    bla_id = score_token_ids[0]

    prev_image_embeds_sample: Optional[torch.Tensor] = None
    prev_cls_preds_sample: Optional[List[int]] = None
    total_samples = 0
    n_vis_tokens = 0

    for batch_idx, (images, captions, _cls_labels, clip_memory) in enumerate(loader):
        images = images.to(device)
        clip_memory = clip_memory.to(device)

        image_embeds, avg_embeds = model.visual_encoder(images)
        n_vis_tokens = int(image_embeds.shape[1])
        clip_mem = torch.permute(clip_memory, (1, 0, 2))
        query_embed = model.vision_proj(avg_embeds)
        hs = model.memory(clip_mem, None, query_embed.unsqueeze(0), None).squeeze(0).squeeze(1)
        avg_cat = torch.cat((avg_embeds, hs), 1)
        cls_logits = model.cls_head(avg_cat).view(-1, 4, 18)
        cls_preds = torch.argmax(F.softmax(cls_logits, dim=1), dim=1).cpu().tolist()

        bsz = image_embeds.size(0)
        if bsz > 1:
            swapped_image_embeds = torch.roll(image_embeds, shifts=1, dims=0)
            swapped_cls_preds = [cls_preds[-1]] + cls_preds[:-1]
            prev_image_embeds_sample = image_embeds[0:1].detach()
            prev_cls_preds_sample = list(cls_preds[0])
        else:
            assert prev_image_embeds_sample is not None and prev_cls_preds_sample is not None
            swapped_image_embeds = prev_image_embeds_sample
            swapped_cls_preds = [prev_cls_preds_sample]

        prompts = [" ".join(SCORES[c] for c in row) + " " for row in cls_preds]
        full_texts = [p + cap for p, cap in zip(prompts, captions)]
        tok = tokenizer(full_texts, padding="longest", truncation=True, return_tensors="pt").to(device)
        tok.input_ids[:, 0] = bos_id

        swapped_prompt_tensor = torch.tensor(
            [[score_token_ids[c] for c in row] for row in swapped_cls_preds],
            dtype=tok.input_ids.dtype,
            device=device,
        )
        swap_prompt_input_ids = tok.input_ids.clone()
        swap_prompt_input_ids[:, 1:19] = swapped_prompt_tensor

        seq_len = int(tok.input_ids.size(1))
        if seq_len <= 19:
            continue

        encoder_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=device)
        zero_image_embeds = torch.zeros_like(image_embeds)

        target_ids = tok.input_ids[:, 19:]
        valid_body = (target_ids != pad_id) & (target_ids != sep_id)
        after_first_mask = valid_body.clone()
        after_first_mask[:, 0] = False

        is_disease = disease_mask_vocab[target_ids] & valid_body
        is_laterality = laterality_mask_vocab[target_ids] & valid_body
        is_temporal = temporal_mask_vocab[target_ids] & valid_body
        is_other = valid_body & ~(is_disease | is_laterality | is_temporal)

        nll_bucket_masks = {
            "all_body": valid_body,
            "body_after_first": after_first_mask,
            "disease": is_disease,
            "laterality": is_laterality,
            "temporal": is_temporal,
            "other": is_other,
        }
        exp3_acc.register_counts(nll_bucket_masks)

        prompt_ids = tok.input_ids[:, 1:19]
        prompt_all_mask = torch.ones_like(prompt_ids, dtype=torch.bool)
        prompt_pos_mask = prompt_ids == pos_id
        prompt_neg_mask = prompt_ids == neg_id
        prompt_bla_mask = prompt_ids == bla_id

        # 1) Real pass (with attention probs + activations) -> Exp 1, Exp 2 base, Exp 3 prefix_real_12
        ctrl.reset_intervention()
        ctrl.capture_activations = True
        ctrl.clear_activations()
        out_real = model.text_decoder(
            tok.input_ids,
            attention_mask=tok.attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=encoder_atts,
            use_cache=False,
            output_attentions=True,
            return_dict=True,
            mode="multimodal",
        )
        real_acts = _capture_layers(ctrl)
        log_n_vis = math.log(float(n_vis_tokens))

        for layer_idx in range(num_layers):
            cross_attn = ctrl.cross_attn[layer_idx]
            assert cross_attn is not None
            d_self_full = ctrl.delta_self[layer_idx].float()
            h_self_full = ctrl.h_after_self[layer_idx].float()
            d_cross_full = ctrl.delta_cross[layer_idx].float()
            c_mean_full = cross_attn.mean(dim=1).float()

            for g_name, sl, g_mask in (
                ("prompt_all", slice(1, 19), prompt_all_mask),
                ("prompt_pos", slice(1, 19), prompt_pos_mask),
                ("prompt_neg", slice(1, 19), prompt_neg_mask),
                ("prompt_bla", slice(1, 19), prompt_bla_mask),
                ("body_all", slice(18, -1), valid_body),
            ):
                if not g_mask.any():
                    continue
                d_s = d_self_full[:, sl, :]
                h_s = h_self_full[:, sl, :]
                d_c = d_cross_full[:, sl, :]
                c_m = c_mean_full[:, sl, :]

                n_s = d_s.norm(dim=-1)
                n_h = h_s.norm(dim=-1)
                n_c = d_c.norm(dim=-1)

                c_ent = -(c_m * torch.log(c_m.clamp_min(1e-12))).sum(dim=-1) / log_n_vis
                c_sorted, _ = torch.sort(c_m, dim=-1, descending=True)

                vals = {
                    "norm_delta_self": n_s[g_mask],
                    "norm_delta_cross": n_c[g_mask],
                    "norm_h_after_self": n_h[g_mask],
                    "cross_over_self_ratio": (n_c / (n_s + 1e-8))[g_mask],
                    "cross_over_h_ratio": (n_c / (n_h + 1e-8))[g_mask],
                    "cross_entropy_norm": c_ent[g_mask],
                    "cross_top1": c_sorted[:, :, 0][g_mask],
                    "cross_top5": c_sorted[:, :, :5].sum(dim=-1)[g_mask],
                    "cross_top10": c_sorted[:, :, :10].sum(dim=-1)[g_mask],
                }
                exp1_acc.update(g_name, layer_idx, vals)

        exp3_acc.update("prefix_real_12", _compute_nll(out_real.logits, target_ids), nll_bucket_masks)

        # 2) Swap-all pass -> Exp 2 swap, Exp 3 prefix_real_0
        ctrl.clear_activations()
        out_swap = model.text_decoder(
            tok.input_ids,
            attention_mask=tok.attention_mask,
            encoder_hidden_states=swapped_image_embeds,
            encoder_attention_mask=encoder_atts,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
            mode="multimodal",
        )
        swap_acts = _capture_layers(ctrl)
        exp3_acc.update("prefix_real_0", _compute_nll(out_swap.logits, target_ids), nll_bucket_masks)

        # 3) Zero-all pass -> Exp 2 zero, Exp 3 zero_all
        ctrl.clear_activations()
        out_zero = model.text_decoder(
            tok.input_ids,
            attention_mask=tok.attention_mask,
            encoder_hidden_states=zero_image_embeds,
            encoder_attention_mask=encoder_atts,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
            mode="multimodal",
        )
        zero_acts = _capture_layers(ctrl)
        exp3_acc.update("zero_all", _compute_nll(out_zero.logits, target_ids), nll_bucket_masks)

        ctrl.capture_activations = False
        ctrl.clear_activations()

        # Compute Exp 2 counterfactual layer sensitivity
        for layer_idx in range(num_layers):
            dc_r = real_acts["delta_cross"][layer_idx]
            dc_s = swap_acts["delta_cross"][layer_idx]
            dc_z = zero_acts["delta_cross"][layer_idx]

            h_r = real_acts["h_layer_out"][layer_idx]
            h_s = swap_acts["h_layer_out"][layer_idx]
            h_z = zero_acts["h_layer_out"][layer_idx]

            for g_name, sl, g_mask in (
                ("prompt_all", slice(1, 19), prompt_all_mask),
                ("prompt_pos", slice(1, 19), prompt_pos_mask),
                ("prompt_bla", slice(1, 19), prompt_bla_mask),
                ("body_all", slice(18, -1), valid_body),
            ):
                if not g_mask.any():
                    continue
                dcr = dc_r[:, sl, :]
                dcs = dc_s[:, sl, :]
                dcz = dc_z[:, sl, :]
                hr = h_r[:, sl, :]
                hs_l = h_s[:, sl, :]
                hz = h_z[:, sl, :]

                dc_swap_l2 = (dcr - dcs).norm(dim=-1)
                dc_r_norm = dcr.norm(dim=-1)
                dc_zero_l2 = (dcr - dcz).norm(dim=-1)
                dc_swap_cos = F.cosine_similarity(dcr, dcs, dim=-1)

                h_swap_l2 = (hr - hs_l).norm(dim=-1)
                h_r_norm = hr.norm(dim=-1)
                h_zero_l2 = (hr - hz).norm(dim=-1)
                h_swap_cos = F.cosine_similarity(hr, hs_l, dim=-1)

                vals = {
                    "delta_cross_swap_l2": dc_swap_l2[g_mask],
                    "delta_cross_swap_rel_l2": (dc_swap_l2 / (dc_r_norm + 1e-8))[g_mask],
                    "delta_cross_swap_cos": dc_swap_cos[g_mask],
                    "delta_cross_zero_rel_l2": (dc_zero_l2 / (dc_r_norm + 1e-8))[g_mask],
                    "h_swap_l2": h_swap_l2[g_mask],
                    "h_swap_rel_l2": (h_swap_l2 / (h_r_norm + 1e-8))[g_mask],
                    "h_swap_cos": h_swap_cos[g_mask],
                    "h_zero_rel_l2": (h_zero_l2 / (h_r_norm + 1e-8))[g_mask],
                }
                exp2_acc.update(g_name, layer_idx, vals)

        del real_acts, swap_acts, zero_acts

        # 4) Exp 3: Prefix real-image depth sweep (k = 1..11)
        ctrl.mode = "layer_mask"
        ctrl.swapped_encoder_hidden_states = swapped_image_embeds
        for k in range(1, num_layers):
            ctrl.layer_use_swap = [i >= k for i in range(num_layers)]
            out_k = model.text_decoder(
                tok.input_ids,
                attention_mask=tok.attention_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=encoder_atts,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
                mode="multimodal",
            )
            exp3_acc.update(f"prefix_real_{k}", _compute_nll(out_k.logits, target_ids), nll_bucket_masks)

        # 5) Exp 3: Band-specific swap ablations
        band_masks = {
            "swap_early_0_3": [0 <= i <= 3 for i in range(num_layers)],
            "swap_mid_4_7": [4 <= i <= 7 for i in range(num_layers)],
            "swap_late_8_11": [8 <= i <= 11 for i in range(num_layers)],
        }
        for cond_name, mask_list in band_masks.items():
            ctrl.layer_use_swap = mask_list
            out_band = model.text_decoder(
                tok.input_ids,
                attention_mask=tok.attention_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=encoder_atts,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
                mode="multimodal",
            )
            exp3_acc.update(cond_name, _compute_nll(out_band.logits, target_ids), nll_bucket_masks)

        # 6) Exp 3: 2x2 Path isolation (swap_prompt_only, swap_body_only)
        for path_cond in ("swap_prompt_only", "swap_body_only"):
            ctrl.mode = path_cond
            ctrl.swapped_encoder_hidden_states = swapped_image_embeds
            out_path = model.text_decoder(
                tok.input_ids,
                attention_mask=tok.attention_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=encoder_atts,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
                mode="multimodal",
            )
            exp3_acc.update(path_cond, _compute_nll(out_path.logits, target_ids), nll_bucket_masks)

        # 7) Exp 3: Reference Prompt-Token Swap (real image, swapped prompt tokens)
        ctrl.reset_intervention()
        out_sp = model.text_decoder(
            swap_prompt_input_ids,
            attention_mask=tok.attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=encoder_atts,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
            mode="multimodal",
        )
        exp3_acc.update("swap_prompt_tokens", _compute_nll(out_sp.logits, target_ids), nll_bucket_masks)

        total_samples += bsz
        if (batch_idx + 1) % 10 == 0 or total_samples == len(eval_ds):
            print(f"[depth_diag] processed {total_samples}/{len(eval_ds)} samples ({time.monotonic() - t0:.1f}s)", flush=True)

    ctrl.remove()
    elapsed = round(time.monotonic() - t0, 2)

    exp1_summary = exp1_acc.summarize()
    exp2_summary = exp2_acc.summarize()
    exp3_summary = exp3_acc.summarize()

    # Compute NLL deltas relative to Real_All (prefix_real_12)
    real_nlls = exp3_summary["conditions"]["prefix_real_12"]
    nll_deltas: Dict[str, Dict[str, float]] = {}
    for c, vals in exp3_summary["conditions"].items():
        nll_deltas[c] = {b: vals[b] - real_nlls[b] for b in exp3_acc.buckets}
    exp3_summary["delta_vs_real_all"] = nll_deltas

    payload = {
        "split": args.split,
        "batch_size": args.batch_size,
        "checkpoint": str(args.checkpoint),
        "samples": total_samples,
        "num_decoder_layers": num_layers,
        "encoder_tokens_total": n_vis_tokens,
        "elapsed_sec": elapsed,
        "exp1_observational": exp1_summary,
        "exp2_counterfactual_sensitivity": exp2_summary,
        "exp3_causal_nll": exp3_summary,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.output} in {elapsed}s", flush=True)

    # Print concise summary tables
    print("\n=== Exp 1: Observational Cross-Attention by Layer (Prompt All vs Body All) ===")
    print("Layer | P ||dS|| | P ||dC|| | P ||dC||/||dS|| | P Ent | P Top5 | B ||dC|| | B ||dC||/||dS|| | B Ent | B Top5")
    p1 = exp1_summary["prompt_all"]["per_layer"]
    b1 = exp1_summary["body_all"]["per_layer"]
    for i in range(num_layers):
        print(
            f"  L{i:02d} | {p1['norm_delta_self'][i]:7.3f} | {p1['norm_delta_cross'][i]:7.3f} | "
            f"{p1['cross_over_self_ratio'][i]:13.4f} | {p1['cross_entropy_norm'][i]:5.3f} | {p1['cross_top5'][i]:6.3f} | "
            f"{b1['norm_delta_cross'][i]:7.3f} | {b1['cross_over_self_ratio'][i]:13.4f} | "
            f"{b1['cross_entropy_norm'][i]:5.3f} | {b1['cross_top5'][i]:6.3f}"
        )

    print("\n=== Exp 2: Image-Specific Signal (Real vs Swap/Zero) by Layer ===")
    print("Layer | P dC_swap_L2 | P dC_rel | P dC_cos | P H_swap_L2 | P H_rel | P H_cos | B dC_rel | B H_rel | B H_cos")
    p2 = exp2_summary["prompt_all"]["per_layer"]
    b2 = exp2_summary["body_all"]["per_layer"]
    for i in range(num_layers):
        print(
            f"  L{i:02d} | {p2['delta_cross_swap_l2'][i]:10.4f} | {p2['delta_cross_swap_rel_l2'][i]:8.4f} | "
            f"{p2['delta_cross_swap_cos'][i]:8.4f} | {p2['h_swap_l2'][i]:11.4f} | {p2['h_swap_rel_l2'][i]:7.4f} | "
            f"{p2['h_swap_cos'][i]:7.4f} | {b2['delta_cross_swap_rel_l2'][i]:8.4f} | "
            f"{b2['h_swap_rel_l2'][i]:7.4f} | {b2['h_swap_cos'][i]:7.4f}"
        )

    print("\n=== Exp 3: Causal Cumulative Layer-Depth Sweep & Path Isolation (Body NLL) ===")
    print("Condition          | all_body | dNLL_all | after_1st | dNLL_af | disease | dNLL_dis")
    for c in all_nll_conds:
        nll = exp3_summary["conditions"][c]
        dn = nll_deltas[c]
        print(
            f"{c:<18} | {nll['all_body']:8.4f} | {dn['all_body']:+8.4f} | "
            f"{nll['body_after_first']:9.4f} | {dn['body_after_first']:+7.4f} | "
            f"{nll['disease']:7.4f} | {dn['disease']:+8.4f}"
        )

    del model
    gc.collect()


if __name__ == "__main__":
    main()
