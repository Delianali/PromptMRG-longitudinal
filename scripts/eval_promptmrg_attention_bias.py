#!/usr/bin/env python3
"""Diagnostic measuring Prompt (Self-Attention) vs Visual (Cross-Attention) bias on PromptMRG."""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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


class DecoderActivationTracker:
    """Capture per-layer Self-Attn and Cross-Attn activations and probabilities."""

    def __init__(self, text_decoder: torch.nn.Module):
        self.layers = text_decoder.bert.encoder.layer
        self.num_layers = len(self.layers)
        self.handles: List[Any] = []
        self.delta_self: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.h_after_self: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.delta_cross: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.self_attn: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self.cross_attn: List[Optional[torch.Tensor]] = [None] * self.num_layers

        for idx, layer in enumerate(self.layers):
            self.handles.append(
                layer.attention.output.dense.register_forward_hook(self._make_dense_hook(self.delta_self, idx))
            )
            self.handles.append(
                layer.attention.register_forward_hook(self._make_attn_out_hook(idx))
            )
            self.handles.append(
                layer.attention.self.register_forward_hook(self._make_probs_hook(self.self_attn, idx))
            )
            self.handles.append(
                layer.crossattention.output.dense.register_forward_hook(self._make_dense_hook(self.delta_cross, idx))
            )
            self.handles.append(
                layer.crossattention.self.register_forward_hook(self._make_probs_hook(self.cross_attn, idx))
            )

    @staticmethod
    def _make_dense_hook(storage: List[Optional[torch.Tensor]], idx: int):
        def _hook(_mod, _inp, out):
            storage[idx] = out.detach()
        return _hook

    @staticmethod
    def _make_probs_hook(storage: List[Optional[torch.Tensor]], idx: int):
        def _hook(_mod, _inp, out):
            storage[idx] = out[1].detach() if len(out) >= 3 else None
        return _hook

    def _make_attn_out_hook(self, idx: int):
        def _hook(_mod, _inp, out):
            self.h_after_self[idx] = out[0].detach()
        return _hook

    def clear(self) -> None:
        for idx in range(self.num_layers):
            self.delta_self[idx] = None
            self.h_after_self[idx] = None
            self.delta_cross[idx] = None
            self.self_attn[idx] = None
            self.cross_attn[idx] = None

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


class MetricAccumulator:
    """Accumulate per-layer and token-bucket sums cleanly on CPU."""

    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.buckets = ("all_body", "disease", "laterality", "temporal", "other")
        self.keys = [
            "cross_over_self_ratio",
            "cross_over_h_ratio",
            "norm_delta_self",
            "norm_delta_cross",
            "norm_h_after_self",
            "self_attn_bos",
            "self_attn_prompt",
            "self_attn_prev_body",
            "cross_entropy_norm",
            "cross_top1",
            "cross_top5",
            "cross_top10",
            "vis_entropy_norm",
            "vis_top5",
            "vis_top10",
        ]
        self.counts: Dict[str, int] = {b: 0 for b in self.buckets}
        self.sums: Dict[str, Dict[str, np.ndarray]] = {
            b: {k: np.zeros(num_layers, dtype=np.float64) for k in self.keys}
            for b in self.buckets
        }

    def update(self, bucket: str, layer_idx: int, values: Dict[str, torch.Tensor]) -> None:
        n = int(next(iter(values.values())).numel())
        if n == 0:
            return
        if layer_idx == 0:
            self.counts[bucket] += n
        for k in self.keys:
            self.sums[bucket][k][layer_idx] += float(values[k].sum().item())

    def summarize(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"token_counts": dict(self.counts), "by_bucket": {}}
        for b in self.buckets:
            cnt = max(1, self.counts[b])
            per_layer = {k: (self.sums[b][k] / cnt).tolist() for k in self.keys}
            overall = {k: float(np.mean(per_layer[k])) for k in self.keys}
            bands = {
                "early_0_3": {k: float(np.mean(per_layer[k][0:4])) for k in self.keys},
                "mid_4_7": {k: float(np.mean(per_layer[k][4:8])) for k in self.keys},
                "late_8_11": {k: float(np.mean(per_layer[k][8:12])) for k in self.keys},
            }
            out["by_bucket"][b] = {
                "count": self.counts[b],
                "overall_mean": overall,
                "layer_bands": bands,
                "per_layer": per_layer,
            }
        return out


@torch.inference_mode()
def main() -> None:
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
        default=REVTAF_ROOT / "results/analysis_decoder_attention_bias_2026-12-14/promptmrg_summary.json",
    )
    parser.add_argument(
        "--merge_into",
        type=Path,
        default=REVTAF_ROOT / "results/analysis_decoder_attention_bias_2026-12-14/summary.json",
    )
    args = parser.parse_args()

    os.chdir(PROMPTMRG_ROOT)
    sys.path.insert(0, str(PROMPTMRG_ROOT))

    from dataset.medical_dataset import SCORES, generation_eval, load_clip_features
    from models.blip import blip_decoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(456789)
    np.random.seed(456789)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})
    tokenizer.add_tokens(["[BLA]", "[POS]", "[NEG]", "[UNC]"])

    model_args = argparse.Namespace(
        image_size=224,
        clip_k=21,
        retrieval_source="clip",
        clip_features_path=None,
    )

    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(model_args.image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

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
    model = blip_decoder(model_args, tokenizer, image_size=model_args.image_size, prompt=prompt_temp)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    print(f"[promptmrg] loaded {args.checkpoint} on {device}", flush=True)

    t0 = time.monotonic()
    tracker = DecoderActivationTracker(model.text_decoder)
    num_layers = tracker.num_layers
    acc = MetricAccumulator(num_layers=num_layers)

    token_buckets = _build_token_buckets(tokenizer)
    disease_mask_vocab = token_buckets["disease"].to(device)
    laterality_mask_vocab = token_buckets["laterality"].to(device)
    temporal_mask_vocab = token_buckets["temporal"].to(device)
    pad_id = tokenizer.pad_token_id
    sep_id = tokenizer.sep_token_id
    bos_id = tokenizer.bos_token_id

    total_samples = 0
    nll_sum = 0.0
    nll_tokens = 0
    n_vis_tokens = 0

    for images, captions, _cls_labels, clip_memory in loader:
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

        prompts = [" ".join(SCORES[c] for c in row) + " " for row in cls_preds]
        full_texts = [p + cap for p, cap in zip(prompts, captions)]
        tok = tokenizer(full_texts, padding="longest", truncation=True, return_tensors="pt").to(device)
        tok.input_ids[:, 0] = bos_id

        encoder_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=device)

        tracker.clear()
        outputs = model.text_decoder(
            tok.input_ids,
            attention_mask=tok.attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=encoder_atts,
            use_cache=False,
            output_attentions=True,
            return_dict=True,
            mode="multimodal",
        )

        bsz, seq_len = tok.input_ids.shape
        if seq_len <= 19:
            continue
        target_ids = tok.input_ids[:, 19:]
        valid_body = (target_ids != pad_id) & (target_ids != sep_id)

        shift_logits = outputs.logits[:, 18:-1, :].float()
        losses = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            target_ids.reshape(-1),
            reduction="none",
        ).view(bsz, -1)
        nll_sum += float((losses * valid_body.float()).sum().item())
        nll_tokens += int(valid_body.sum().item())

        is_disease = disease_mask_vocab[target_ids] & valid_body
        is_laterality = laterality_mask_vocab[target_ids] & valid_body
        is_temporal = temporal_mask_vocab[target_ids] & valid_body
        is_other = valid_body & ~(is_disease | is_laterality | is_temporal)

        bucket_masks = {
            "all_body": valid_body,
            "disease": is_disease,
            "laterality": is_laterality,
            "temporal": is_temporal,
            "other": is_other,
        }

        log_n_vis = math.log(float(n_vis_tokens))

        for layer_idx in range(num_layers):
            self_attn = tracker.self_attn[layer_idx]
            cross_attn = tracker.cross_attn[layer_idx]
            assert self_attn is not None and cross_attn is not None
            assert self_attn.shape[2:] == (seq_len, seq_len)
            assert cross_attn.shape[2] == seq_len and cross_attn.shape[3] == n_vis_tokens

            d_self = tracker.delta_self[layer_idx][:, 18:-1, :].float()
            h_self = tracker.h_after_self[layer_idx][:, 18:-1, :].float()
            d_cross = tracker.delta_cross[layer_idx][:, 18:-1, :].float()

            norm_d_self = d_self.norm(dim=-1)
            norm_h_self = h_self.norm(dim=-1)
            norm_d_cross = d_cross.norm(dim=-1)
            cross_over_self = norm_d_cross / (norm_d_self + 1e-8)
            cross_over_h = norm_d_cross / (norm_h_self + 1e-8)

            s_mean = self_attn[:, :, 18:-1, :].mean(dim=1).float()
            c_mean = cross_attn[:, :, 18:-1, :].mean(dim=1).float()

            attn_bos = s_mean[:, :, 0]
            attn_prompt = s_mean[:, :, 1:19].sum(dim=-1)
            attn_prev_body = s_mean[:, :, 19:].sum(dim=-1)

            c_ent = -(c_mean * torch.log(c_mean.clamp_min(1e-12))).sum(dim=-1) / log_n_vis
            c_sorted, _ = torch.sort(c_mean, dim=-1, descending=True)
            c_top1 = c_sorted[:, :, 0]
            c_top5 = c_sorted[:, :, :5].sum(dim=-1)
            c_top10 = c_sorted[:, :, :10].sum(dim=-1)

            layer_tensors = {
                "cross_over_self_ratio": cross_over_self,
                "cross_over_h_ratio": cross_over_h,
                "norm_delta_self": norm_d_self,
                "norm_delta_cross": norm_d_cross,
                "norm_h_after_self": norm_h_self,
                "self_attn_bos": attn_bos,
                "self_attn_prompt": attn_prompt,
                "self_attn_prev_body": attn_prev_body,
                "cross_entropy_norm": c_ent,
                "cross_top1": c_top1,
                "cross_top5": c_top5,
                "cross_top10": c_top10,
                "vis_entropy_norm": c_ent,
                "vis_top5": c_top5,
                "vis_top10": c_top10,
            }
            for b_name, b_mask in bucket_masks.items():
                if not b_mask.any():
                    continue
                acc.update(b_name, layer_idx, {k: v[b_mask] for k, v in layer_tensors.items()})

        total_samples += bsz

    tracker.remove()
    summary = acc.summarize()
    summary["samples"] = total_samples
    summary["mean_body_nll"] = nll_sum / max(1, nll_tokens)
    summary["encoder_tokens_total"] = n_vis_tokens
    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)

    del model
    gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": args.split,
        "batch_size": args.batch_size,
        "checkpoint": str(args.checkpoint),
        "model": summary,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)

    if args.merge_into.is_file():
        merged = json.loads(args.merge_into.read_text(encoding="utf-8"))
        merged.setdefault("runs", {})["promptmrg"] = str(args.checkpoint.parent.relative_to(REVTAF_ROOT))
        merged.setdefault("models", {})["promptmrg"] = summary
        args.merge_into.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        print(f"Merged promptmrg into {args.merge_into}", flush=True)

    for b in ("all_body", "disease", "laterality", "temporal", "other"):
        ov = summary["by_bucket"][b]["overall_mean"]
        cnt = summary["by_bucket"][b]["count"]
        print(
            f"promptmrg | {b:<10} | n={cnt:>5} | ||X||/||S||={ov['cross_over_self_ratio']:.4f} | "
            f"||X||/||H||={ov['cross_over_h_ratio']:.4f} | Prompt={ov['self_attn_prompt']:.4f} | "
            f"VEnt={ov['vis_entropy_norm']:.4f} | VTop5={ov['vis_top5']:.4f} | VTop10={ov['vis_top10']:.4f}"
        )


if __name__ == "__main__":
    main()
