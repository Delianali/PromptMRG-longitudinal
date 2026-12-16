#!/usr/bin/env python3
"""Method 3: Inference-Time Visual Potential Probe on PromptMRG RAD-DINO CrossLR-5x.

Optimizations:
- Encodes images & classifies prompts once across all 737 val samples, then frees visual_encoder.
- Runs decoding in bfloat16 autocast with decode_batch_size=64.
- Incrementally saves summary.json after each condition.

Track 1 (Beam=3): Scale Cross-Attention residual output in late layers (8-11) by alpha.
Track 2 (Greedy): Visual Contrastive Decoding (VCD) against batch-rolled swapped image_embeds.
Evaluates NLG (BLEU, METEOR, ROUGE_L), CheXbert CE (P/R/F1), and report-level Laterality F1.
"""

import argparse
import gc
import json
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import BertTokenizer

PROMPTMRG_ROOT = Path("/data4/chm/PromptMRG")
REVTAF_ROOT = Path("/data4/chm/REVTAF")

LATERALITY_TERMS = ("left", "right", "bilateral")
LATERALITY_PATTERNS = {
    term: re.compile(rf"\b{term}\b", flags=re.IGNORECASE) for term in LATERALITY_TERMS
}


def compute_laterality_metrics(gts: Sequence[str], res: Sequence[str]) -> Dict[str, Any]:
    """Compute report-level presence P/R/F1 (micro and per-class) for left/right/bilateral."""
    assert len(gts) == len(res)
    per_class: Dict[str, Dict[str, float]] = {}
    total_tp = total_fp = total_fn = 0

    for term, pat in LATERALITY_PATTERNS.items():
        tp = fp = fn = 0
        for gt, pred in zip(gts, res):
            gt_has = bool(pat.search(gt))
            pred_has = bool(pat.search(pred))
            if gt_has and pred_has:
                tp += 1
            elif pred_has and not gt_has:
                fp += 1
            elif gt_has and not pred_has:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[term] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    )
    return {
        "lat_micro_precision": micro_p,
        "lat_micro_recall": micro_r,
        "lat_micro_f1": micro_f1,
        "per_class": per_class,
    }


class CachedLinear(nn.Module):
    """2-slot wrapper around Cross-Attention key/value Linear to avoid re-projecting static image_embeds per step."""

    def __init__(self, linear: nn.Module, max_slots: int = 2) -> None:
        super().__init__()
        self.linear = linear
        self.max_slots = max_slots
        self._cache: OrderedDict[Tuple[int, Tuple[int, ...], torch.dtype], torch.Tensor] = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        key = (x.data_ptr(), tuple(x.shape), x.dtype)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        out = self.linear(x)
        if len(self._cache) >= self.max_slots:
            self._cache.popitem(last=False)
        self._cache[key] = out
        return out


def install_cross_kv_caches(text_decoder: nn.Module) -> List[CachedLinear]:
    """Wrap crossattention.self.{key,value} on all decoder layers with CachedLinear."""
    wrappers: List[CachedLinear] = []
    for layer in text_decoder.bert.encoder.layer:
        ca_self = layer.crossattention.self
        if not isinstance(ca_self.key, CachedLinear):
            ca_self.key = CachedLinear(ca_self.key, max_slots=2)
        if not isinstance(ca_self.value, CachedLinear):
            ca_self.value = CachedLinear(ca_self.value, max_slots=2)
        wrappers.append(ca_self.key)
        wrappers.append(ca_self.value)
    return wrappers


def clear_kv_caches(wrappers: Sequence[CachedLinear]) -> None:
    for w in wrappers:
        w.clear_cache()


def patch_kv_cache_for_generation(text_decoder: torch.nn.Module) -> None:
    """Ensure prepare_inputs_for_generation accepts both past and past_key_values kwargs."""
    orig_prepare = text_decoder.prepare_inputs_for_generation

    def _wrapped(input_ids, past=None, attention_mask=None, **model_kwargs):
        if past is None and model_kwargs.get("past_key_values") is not None:
            past = model_kwargs.pop("past_key_values")
        return orig_prepare(
            input_ids, past=past, attention_mask=attention_mask, **model_kwargs
        )

    text_decoder.prepare_inputs_for_generation = _wrapped


def register_late_cross_scale_hooks(
    text_decoder: torch.nn.Module,
    layers: Sequence[int],
    alpha: float,
) -> List[Any]:
    """Scale crossattention.output.dense output by alpha on selected decoder layers."""
    if abs(alpha - 1.0) < 1e-8:
        return []
    handles = []
    bert_layers = text_decoder.bert.encoder.layer
    for l_idx in layers:
        mod = bert_layers[l_idx].crossattention.output.dense

        def _hook(_module, _inputs, output, scale=alpha):
            return output * scale

        handles.append(mod.register_forward_hook(_hook))
    return handles


@torch.inference_mode()
def pre_encode_dataset(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    scores_vocab: Sequence[str],
) -> Tuple[torch.Tensor, List[str], List[str], float]:
    """Encode all images & predict prompts once, returning CPU bf16 embeds + prompts + captions."""
    t0 = time.monotonic()
    embeds_chunks: List[torch.Tensor] = []
    all_prompts: List[str] = []
    all_captions: List[str] = []
    total_batches = len(loader)

    for b_idx, (images, captions, _cls_labels, clip_memory) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        clip_memory = clip_memory.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            image_embeds, cls_preds = model._encode_and_classify(images, clip_memory)
        cls_probs = F.softmax(cls_preds.float(), dim=1)
        cls_indices = torch.argmax(cls_probs, dim=1).cpu().numpy().tolist()
        prompts = [" ".join([scores_vocab[c] for c in row]) + " " for row in cls_indices]

        embeds_chunks.append(image_embeds.to(torch.bfloat16).cpu())
        all_prompts.extend(prompts)
        all_captions.extend(captions)
        if b_idx % 10 == 0 or b_idx == total_batches:
            print(
                f"  [encode] batch {b_idx}/{total_batches} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    all_embeds = torch.cat(embeds_chunks, dim=0).contiguous()
    return all_embeds, all_prompts, all_captions, round(time.monotonic() - t0, 2)


@torch.inference_mode()
def run_beam3_condition(
    model: torch.nn.Module,
    cached_embeds: torch.Tensor,
    cached_prompts: Sequence[str],
    cached_captions: Sequence[str],
    tokenizer: BertTokenizer,
    device: torch.device,
    decode_batch_size: int,
    kv_wrappers: Sequence[CachedLinear],
    alpha: float,
    scale_layers: Sequence[int] = (8, 9, 10, 11),
    beam_size: int = 3,
    gen_max_len: int = 150,
    gen_min_len: int = 100,
) -> Tuple[List[str], List[str], float]:
    t0 = time.monotonic()
    handles = register_late_cross_scale_hooks(model.text_decoder, scale_layers, alpha)
    gts = list(cached_captions)
    res: List[str] = []
    n_samples = len(gts)
    num_batches = (n_samples + decode_batch_size - 1) // decode_batch_size

    try:
        for b_idx, start in enumerate(range(0, n_samples, decode_batch_size), start=1):
            end = min(start + decode_batch_size, n_samples)
            batch_prompts = list(cached_prompts[start:end])
            image_embeds = cached_embeds[start:end].to(device, non_blocking=True)
            image_embeds = image_embeds.repeat_interleave(beam_size, dim=0)
            image_atts = torch.ones(
                image_embeds.size()[:-1], dtype=torch.long, device=device
            )

            tok = tokenizer(batch_prompts, return_tensors="pt")
            input_ids = tok.input_ids.to(device)
            attn_masks = tok.attention_mask.to(device)
            input_ids[:, 0] = tokenizer.bos_token_id
            input_ids = input_ids[:, :-1]
            attn_masks = attn_masks[:, :-1]

            clear_kv_caches(kv_wrappers)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model.text_decoder.generate(
                        input_ids=input_ids,
                        min_length=gen_min_len,
                        max_new_tokens=gen_max_len,
                        num_beams=beam_size,
                        eos_token_id=tokenizer.sep_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        repetition_penalty=1.0,
                        attention_mask=attn_masks,
                        encoder_hidden_states=image_embeds,
                        encoder_attention_mask=image_atts,
                    )
            finally:
                clear_kv_caches(kv_wrappers)

            for i, output in enumerate(outputs):
                caption = tokenizer.decode(output, skip_special_tokens=True)
                res.append(caption[len(batch_prompts[i]) :])

            if b_idx % 5 == 0 or b_idx == num_batches or b_idx == 1:
                print(
                    f"  [beam3 alpha={alpha}] batch {b_idx}/{num_batches} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        clear_kv_caches(kv_wrappers)
        for h in handles:
            h.remove()
    return gts, res, round(time.monotonic() - t0, 2)


@torch.inference_mode()
def run_greedy_vcd_condition(
    model: torch.nn.Module,
    cached_embeds: torch.Tensor,
    cached_prompts: Sequence[str],
    cached_captions: Sequence[str],
    tokenizer: BertTokenizer,
    device: torch.device,
    decode_batch_size: int,
    kv_wrappers: Sequence[CachedLinear],
    vcd_weight: float = 0.0,
    alpha: float = 1.0,
    scale_layers: Sequence[int] = (8, 9, 10, 11),
    gen_max_len: int = 150,
    gen_min_len: int = 100,
) -> Tuple[List[str], List[str], float]:
    t0 = time.monotonic()
    handles = register_late_cross_scale_hooks(model.text_decoder, scale_layers, alpha)
    gts = list(cached_captions)
    res: List[str] = []
    n_samples = len(gts)
    num_batches = (n_samples + decode_batch_size - 1) // decode_batch_size

    bos_id = tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    use_vcd = abs(vcd_weight) > 1e-8

    try:
        for b_idx, start in enumerate(range(0, n_samples, decode_batch_size), start=1):
            end = min(start + decode_batch_size, n_samples)
            batch_prompts = list(cached_prompts[start:end])
            image_embeds = cached_embeds[start:end].to(device, non_blocking=True)
            bsz = image_embeds.size(0)
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=device)

            if use_vcd:
                if bsz > 1:
                    swapped_embeds = torch.roll(image_embeds, shifts=1, dims=0)
                else:
                    swapped_embeds = torch.zeros_like(image_embeds)
            else:
                swapped_embeds = None

            tok = tokenizer(batch_prompts, return_tensors="pt")
            input_ids = tok.input_ids.to(device)
            attn_mask = tok.attention_mask.to(device)
            input_ids[:, 0] = bos_id
            input_ids = input_ids[:, :-1]
            attn_mask = attn_mask[:, :-1]

            generated = input_ids
            cur_attn_mask = attn_mask
            past_real = None
            past_swap = None
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)

            clear_kv_caches(kv_wrappers)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for _step in range(gen_max_len):
                        step_input = generated if past_real is None else generated[:, -1:]
                        if past_real is not None:
                            cur_attn_mask = torch.cat(
                                [
                                    cur_attn_mask,
                                    torch.ones((bsz, 1), dtype=torch.long, device=device),
                                ],
                                dim=1,
                            )

                        out_real = model.text_decoder(
                            input_ids=step_input,
                            attention_mask=cur_attn_mask,
                            encoder_hidden_states=image_embeds,
                            encoder_attention_mask=image_atts,
                            past_key_values=past_real,
                            use_cache=True,
                            return_dict=True,
                            mode="multimodal",
                        )
                        past_real = out_real.past_key_values
                        logits_real = out_real.logits[:, -1, :].float()

                        if use_vcd:
                            out_swap = model.text_decoder(
                                input_ids=step_input,
                                attention_mask=cur_attn_mask,
                                encoder_hidden_states=swapped_embeds,
                                encoder_attention_mask=image_atts,
                                past_key_values=past_swap,
                                use_cache=True,
                                return_dict=True,
                                mode="multimodal",
                            )
                            past_swap = out_swap.past_key_values
                            logits_swap = out_swap.logits[:, -1, :].float()
                            next_logits = (1.0 + vcd_weight) * logits_real - vcd_weight * logits_swap
                        else:
                            next_logits = logits_real

                        if generated.size(1) < gen_min_len:
                            next_logits[:, sep_id] = -float("inf")

                        next_token = torch.argmax(next_logits, dim=-1)
                        next_token = torch.where(
                            finished,
                            torch.full_like(next_token, pad_id),
                            next_token,
                        )
                        generated = torch.cat([generated, next_token.unsqueeze(-1)], dim=1)
                        finished = finished | (next_token == sep_id)
                        if finished.all():
                            break
            finally:
                clear_kv_caches(kv_wrappers)

            for i, output in enumerate(generated):
                caption = tokenizer.decode(output, skip_special_tokens=True)
                res.append(caption[len(batch_prompts[i]) :])

            print(
                f"  [greedy alpha={alpha} w={vcd_weight}] batch {b_idx}/{num_batches} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )
    finally:
        clear_kv_caches(kv_wrappers)
        for h in handles:
            h.remove()

    return gts, res, round(time.monotonic() - t0, 2)


def evaluate_predictions(
    gts: Sequence[str],
    res: Sequence[str],
    compute_scores_fn,
    chexbert_metrics,
) -> Dict[str, Any]:
    nlg = compute_scores_fn(
        {i: [gt] for i, gt in enumerate(gts)},
        {i: [re_txt] for i, re_txt in enumerate(res)},
    )
    ce = chexbert_metrics.compute(list(gts), list(res))
    lat = compute_laterality_metrics(gts, res)
    return {
        "nlg": {k: float(v) for k, v in nlg.items()},
        "ce": {k: float(v) for k, v in ce.items()},
        "laterality": lat,
    }


def save_summary(
    out_path: Path,
    args: argparse.Namespace,
    n_samples: int,
    encode_elapsed: float,
    scale_layers: Sequence[int],
    results: Dict[str, Any],
    sample_predictions: Dict[str, List[Dict[str, str]]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "split": args.split,
        "samples": n_samples,
        "encode_batch_size": args.batch_size,
        "decode_batch_size": args.decode_batch_size,
        "encode_elapsed_sec": encode_elapsed,
        "checkpoint": str(args.checkpoint),
        "scale_layers": list(scale_layers),
        "conditions": results,
        "sample_predictions": sample_predictions,
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    os.chdir(PROMPTMRG_ROOT)
    sys.path.insert(0, str(PROMPTMRG_ROOT))

    from dataset import build_visual_transforms
    from dataset.medical_dataset import SCORES, generation_eval, load_clip_features
    from models.blip import blip_decoder
    from models.rad_dino_visual import add_visual_backbone_args, resolve_visual_backbone_config
    from modules.metrics import compute_scores
    from modules.metrics_clinical import CheXbertMetrics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument(
        "--mode",
        default="greedy_val",
        choices=["greedy_val", "beam3_late_scale"],
    )
    parser.add_argument("--alphas", type=str, default="1.0,1.5,2.0")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--decode_batch_size", type=int, default=64)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROMPTMRG_ROOT
        / "results/promptmrg_rad_dino_cross_lr5x_2026-12-14/longitudinal/model_best.pth",
    )
    parser.add_argument(
        "--ann_path",
        type=Path,
        default=REVTAF_ROOT
        / "data/mimic_cxr/annotations/mimic_annotation_promptmrg_longitudinal.json",
    )
    parser.add_argument(
        "--image_dir",
        type=Path,
        default=REVTAF_ROOT / "data/mimic_cxr/images",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROMPTMRG_ROOT / "results/analysis_inference_visual_probe_2026-12-15",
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

    image_size = (
        int(visual_cfg.get("image_size", 518)) if visual_cfg.get("enabled", False) else 224
    )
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
        print(f"[visual_probe] loaded cross_norm_gate config from {gate_cfg_path}", flush=True)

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

    print(
        f"[visual_probe] loaded {args.checkpoint} on {device} (split={args.split}, n={len(eval_ds)}, encode_bs={args.batch_size}, decode_bs={args.decode_batch_size})",
        flush=True,
    )

    # Pre-encode all images & prompts once, then free RAD-DINO visual encoder
    cached_embeds, cached_prompts, cached_captions, encode_elapsed = pre_encode_dataset(
        model, loader, device, SCORES
    )
    print(
        f"[visual_probe] pre-encoded {len(cached_captions)} samples in {encode_elapsed}s; embeds shape={tuple(cached_embeds.shape)}",
        flush=True,
    )
    model.visual_encoder = None
    model.vision_proj = None
    model.memory = None
    model.cls_head = None
    gc.collect()
    torch.cuda.empty_cache()

    kv_wrappers = install_cross_kv_caches(model.text_decoder)
    patch_kv_cache_for_generation(model.text_decoder)

    chexbert_metrics = CheXbertMetrics(
        "./checkpoints/stanford/chexbert/chexbert.pth", args.decode_batch_size, device
    )

    out_path = args.output_dir / "summary.json"
    results: Dict[str, Any] = {}
    sample_predictions: Dict[str, List[Dict[str, str]]] = {}
    scale_layers = [8, 9, 10, 11]

    if args.mode == "beam3_late_scale":
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        for alpha in alphas:
            cond_name = f"beam3_alpha_{alpha}"
            print(
                f"[visual_probe] running {cond_name} (alpha={alpha}, split={args.split})...",
                flush=True,
            )
            gts, res, elapsed = run_beam3_condition(
                model,
                cached_embeds,
                cached_prompts,
                cached_captions,
                tokenizer,
                device,
                decode_batch_size=args.decode_batch_size,
                kv_wrappers=kv_wrappers,
                alpha=alpha,
                scale_layers=scale_layers,
            )
            metrics = evaluate_predictions(gts, res, compute_scores, chexbert_metrics)
            metrics["elapsed_sec"] = elapsed
            results[cond_name] = metrics
            sample_predictions[cond_name] = [
                {"gt": g, "pred": p} for g, p in zip(gts[:10], res[:10])
            ]
            save_summary(
                out_path,
                args,
                len(eval_ds),
                encode_elapsed,
                scale_layers,
                results,
                sample_predictions,
            )
            print(
                f"  -> {cond_name}: BLEU_4={metrics['nlg']['BLEU_4']:.4f}, "
                f"ROUGE_L={metrics['nlg']['ROUGE_L']:.4f}, "
                f"CE_P={metrics['ce']['ce_precision']:.4f}, "
                f"CE_R={metrics['ce']['ce_recall']:.4f}, "
                f"CE_F1={metrics['ce']['ce_f1']:.4f}, "
                f"Lat_F1={metrics['laterality']['lat_micro_f1']:.4f} ({elapsed}s)",
                flush=True,
            )
    else:
        for cond_name, alpha, w in (
            ("greedy_baseline", 1.0, 0.0),
            ("greedy_late_scale_1.5", 1.5, 0.0),
            ("greedy_late_scale_2.0", 2.0, 0.0),
            ("greedy_late_scale_3.0", 3.0, 0.0),
            ("greedy_vcd_swap_0.5", 1.0, 0.5),
            ("greedy_vcd_swap_1.0", 1.0, 1.0),
        ):
            print(
                f"[visual_probe] running {cond_name} (alpha={alpha}, w={w})...",
                flush=True,
            )
            gts, res, elapsed = run_greedy_vcd_condition(
                model,
                cached_embeds,
                cached_prompts,
                cached_captions,
                tokenizer,
                device,
                decode_batch_size=args.decode_batch_size,
                kv_wrappers=kv_wrappers,
                vcd_weight=w,
                alpha=alpha,
                scale_layers=scale_layers,
            )
            metrics = evaluate_predictions(gts, res, compute_scores, chexbert_metrics)
            metrics["elapsed_sec"] = elapsed
            results[cond_name] = metrics
            sample_predictions[cond_name] = [
                {"gt": g, "pred": p} for g, p in zip(gts[:10], res[:10])
            ]
            save_summary(
                out_path,
                args,
                len(eval_ds),
                encode_elapsed,
                scale_layers,
                results,
                sample_predictions,
            )
            print(
                f"  -> {cond_name}: BLEU_4={metrics['nlg']['BLEU_4']:.4f}, "
                f"ROUGE_L={metrics['nlg']['ROUGE_L']:.4f}, "
                f"CE_P={metrics['ce']['ce_precision']:.4f}, "
                f"CE_R={metrics['ce']['ce_recall']:.4f}, "
                f"CE_F1={metrics['ce']['ce_f1']:.4f}, "
                f"Lat_F1={metrics['laterality']['lat_micro_f1']:.4f} ({elapsed}s)",
                flush=True,
            )

    print(f"\n[visual_probe] all conditions done. Saved summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
