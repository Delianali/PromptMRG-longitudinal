#!/usr/bin/env python3
"""Zero-retraining post-hoc Prompt logit calibration for DQ-E1 on Longitudinal-MIMIC.

Fits all calibration parameters strictly on `val` (N=737) to maximize Prompt Example-F1,
then evaluates Prompt-branch metrics and end-to-end beam-3 report generation on `test` (N=2,058).
"""

import argparse
import gc
import json
import os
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

CONDITIONS_14 = [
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
]


def unwrap_cfg(path: Path, key: str) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get(key, data)


def load_clean_state_dict(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    return {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}


class CachedLinear(nn.Module):
    """2-slot cache around Cross-Attention K/V projections during decoding."""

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


def patch_kv_cache_for_generation(text_decoder: nn.Module) -> None:
    orig_prepare = text_decoder.prepare_inputs_for_generation

    def _wrapped(input_ids, past=None, attention_mask=None, **model_kwargs):
        if past is None and model_kwargs.get("past_key_values") is not None:
            past = model_kwargs.pop("past_key_values")
        return orig_prepare(input_ids, past=past, attention_mask=attention_mask, **model_kwargs)

    text_decoder.prepare_inputs_for_generation = _wrapped


def compute_prompt_metrics(preds: np.ndarray, gts: np.ndarray) -> Dict[str, Any]:
    """Compute overall and per-disease metrics on (N, 14) class predictions [BLA=0, POS=1, NEG=2, UNC=3]."""
    assert preds.shape == gts.shape and preds.shape[1] == 14
    pred_pos = preds == 1
    gt_pos = gts == 1

    # Micro F1
    tp_all = int((pred_pos & gt_pos).sum())
    fp_all = int((pred_pos & ~gt_pos).sum())
    fn_all = int((~pred_pos & gt_pos).sum())
    micro_p = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    micro_r = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
    micro_f1 = (2 * tp_all / (2 * tp_all + fp_all + fn_all)) if (2 * tp_all + fp_all + fn_all) > 0 else 0.0

    # Example-based P / R / F1 (same formula as CheXbertMetrics.compute)
    tp_eg = (pred_pos & gt_pos).sum(axis=1).astype(np.float64)
    fp_eg = (pred_pos & ~gt_pos).sum(axis=1).astype(np.float64)
    fn_eg = (~pred_pos & gt_pos).sum(axis=1).astype(np.float64)
    ex_p = np.nan_to_num(tp_eg / (tp_eg + fp_eg)).mean()
    ex_r = np.nan_to_num(tp_eg / (tp_eg + fn_eg)).mean()
    ex_f1 = np.nan_to_num(tp_eg / (tp_eg + 0.5 * (fp_eg + fn_eg))).mean()

    acc4 = float((preds == gts).mean())

    per_disease: List[Dict[str, Any]] = []
    for i, name in enumerate(CONDITIONS_14):
        p = preds[:, i]
        g = gts[:, i]
        tp = int(((p == 1) & (g == 1)).sum())
        fp = int(((p == 1) & (g != 1)).sum())
        fn = int(((p != 1) & (g == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        per_disease.append(
            {
                "idx": i,
                "disease": name,
                "pos_gt": int((g == 1).sum()),
                "pos_pred": int((p == 1).sum()),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "acc4": float((p == g).mean()),
            }
        )

    macro_f1 = float(np.mean([r["f1"] for r in per_disease]))
    return {
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "macro_f1": macro_f1,
        "example_precision": float(ex_p),
        "example_recall": float(ex_r),
        "example_f1": float(ex_f1),
        "acc4": acc4,
        "per_disease": per_disease,
    }


def apply_pos_bias(logits: np.ndarray, pos_bias_14: np.ndarray) -> np.ndarray:
    """Add pos_bias_14 (14,) to class=1 ([POS]) logits for indices 0..13, returning argmax (N, 18)."""
    adj = logits.copy()
    adj[:, 1, :14] += pos_bias_14.reshape(1, 14)
    return np.argmax(adj, axis=1)


def fast_example_f1_from_logits(logits: np.ndarray, gts: np.ndarray, pos_bias_14: np.ndarray) -> float:
    preds = apply_pos_bias(logits, pos_bias_14)[:, :14]
    pred_pos = preds == 1
    gt_pos = gts == 1
    tp_eg = (pred_pos & gt_pos).sum(axis=1).astype(np.float64)
    fp_eg = (pred_pos & ~gt_pos).sum(axis=1).astype(np.float64)
    fn_eg = (~pred_pos & gt_pos).sum(axis=1).astype(np.float64)
    denom = tp_eg + 0.5 * (fp_eg + fn_eg)
    ex_f1 = np.where(denom > 0, tp_eg / denom, 0.0)
    return float(ex_f1.mean())


def fit_global_pos_bias(val_logits: np.ndarray, val_gts: np.ndarray) -> Tuple[np.ndarray, float]:
    grid = np.round(np.arange(-2.0, 2.0001, 0.02), 4)
    best_delta = 0.0
    best_score = -1.0
    for d in grid:
        bias = np.full(14, d, dtype=np.float32)
        score = fast_example_f1_from_logits(val_logits, val_gts, bias)
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and abs(d) < abs(best_delta)):
            best_score = score
            best_delta = float(d)
    return np.full(14, best_delta, dtype=np.float32), best_delta


def fit_logit_adj_alpha(
    val_logits: np.ndarray, val_gts: np.ndarray, prior_probs_14: np.ndarray
) -> Tuple[np.ndarray, float]:
    log_p = np.log(np.clip(prior_probs_14, 1e-8, 1.0)).astype(np.float32)
    grid = np.round(np.arange(-1.0, 1.5001, 0.02), 4)
    best_alpha = 0.0
    best_score = -1.0
    for a in grid:
        bias = a * log_p
        score = fast_example_f1_from_logits(val_logits, val_gts, bias)
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and abs(a) < abs(best_alpha)):
            best_score = score
            best_alpha = float(a)
    return (best_alpha * log_p).astype(np.float32), best_alpha


def fit_per_disease_pos_bias(
    val_logits: np.ndarray,
    val_gts: np.ndarray,
    lambda_reg: float = 0.01,
    init_bias: np.ndarray = None,
    max_passes: int = 8,
) -> np.ndarray:
    grid = np.round(np.arange(-2.0, 2.0001, 0.05), 4)

    def _run_from(start_bias: np.ndarray) -> Tuple[np.ndarray, float]:
        bias = start_bias.copy().astype(np.float32)
        cur_f1 = fast_example_f1_from_logits(val_logits, val_gts, bias)
        cur_obj = cur_f1 - lambda_reg * float(np.mean(bias ** 2))
        for _ in range(max_passes):
            changed = False
            for idx in range(14):
                best_d = float(bias[idx])
                best_obj = cur_obj
                cand = bias.copy()
                for d in grid:
                    cand[idx] = d
                    f1 = fast_example_f1_from_logits(val_logits, val_gts, cand)
                    obj = f1 - lambda_reg * float(np.mean(cand ** 2))
                    if obj > best_obj + 1e-12 or (
                        abs(obj - best_obj) <= 1e-12 and abs(d) < abs(best_d)
                    ):
                        best_obj = obj
                        best_d = float(d)
                if abs(best_d - float(bias[idx])) > 1e-6:
                    bias[idx] = best_d
                    cur_obj = best_obj
                    changed = True
            if not changed:
                break
        return bias, cur_obj

    cand_zero, obj_zero = _run_from(np.zeros(14, dtype=np.float32))
    if init_bias is not None:
        cand_init, obj_init = _run_from(init_bias)
        if obj_init > obj_zero + 1e-12:
            return cand_init
    return cand_zero


@torch.inference_mode()
def encode_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cache_embeds: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str], torch.Tensor]:
    logits_list: List[np.ndarray] = []
    gts_list: List[np.ndarray] = []
    captions_list: List[str] = []
    embeds_list: List[torch.Tensor] = []

    for images, captions, cls_labels, clip_memory in loader:
        images = images.to(device, non_blocking=True)
        clip_memory = clip_memory.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            image_embeds, cls_preds = model._encode_and_classify(images, clip_memory)
        logits_list.append(cls_preds.float().cpu().numpy())
        gts_list.append(cls_labels[:, :14].numpy())
        captions_list.extend(captions)
        if cache_embeds:
            embeds_list.append(image_embeds.to(torch.bfloat16).cpu())

    all_logits = np.concatenate(logits_list, axis=0)
    all_gts = np.concatenate(gts_list, axis=0)
    all_embeds = torch.cat(embeds_list, dim=0).contiguous() if cache_embeds else torch.empty(0)
    return all_logits, all_gts, captions_list, all_embeds


@torch.inference_mode()
def generate_beam3(
    model: nn.Module,
    cached_embeds: torch.Tensor,
    prompts: Sequence[str],
    tokenizer: BertTokenizer,
    device: torch.device,
    kv_wrappers: Sequence[CachedLinear],
    decode_batch_size: int = 64,
    beam_size: int = 3,
    gen_max_len: int = 150,
    gen_min_len: int = 100,
) -> Tuple[List[str], float]:
    t0 = time.monotonic()
    res: List[str] = []
    n = len(prompts)
    num_batches = (n + decode_batch_size - 1) // decode_batch_size

    for b_idx, start in enumerate(range(0, n, decode_batch_size), start=1):
        end = min(start + decode_batch_size, n)
        batch_prompts = list(prompts[start:end])
        image_embeds = cached_embeds[start:end].to(device, non_blocking=True)
        image_embeds = image_embeds.repeat_interleave(beam_size, dim=0)
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=device)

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

        if b_idx % 10 == 0 or b_idx == num_batches:
            print(f"    [decode] batch {b_idx}/{num_batches} ({time.monotonic() - t0:.1f}s)", flush=True)

    return res, round(time.monotonic() - t0, 2)


def evaluate_generated_reports(
    gts: Sequence[str],
    res: Sequence[str],
    compute_scores_fn,
    chexbert_metrics,
    gt_chexbert_cache: np.ndarray = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    nlg = compute_scores_fn(
        {i: [gt] for i, gt in enumerate(gts)},
        {i: [r] for i, r in enumerate(res)},
    )

    # Run CheXbert once on res (and gt if not cached) using the exact same model
    if gt_chexbert_cache is None:
        gts_cb = []
        for i in range(0, len(gts), chexbert_metrics.mbatch_size):
            gts_cb.extend(chexbert_metrics.chexbert(list(gts[i : i + chexbert_metrics.mbatch_size])).tolist())
        gt_chexbert_cache = np.array(gts_cb)

    res_cb = []
    for i in range(0, len(res), chexbert_metrics.mbatch_size):
        res_cb.extend(chexbert_metrics.chexbert(list(res[i : i + chexbert_metrics.mbatch_size])).tolist())
    res_cb = np.array(res_cb)

    gt_pos = gt_chexbert_cache == 1
    res_pos = res_cb == 1

    tp = (res_pos & gt_pos).astype(float)
    fp = (res_pos & ~gt_pos).astype(float)
    fn = (~res_pos & gt_pos).astype(float)

    tp_eg = tp.sum(1)
    fp_eg = fp.sum(1)
    fn_eg = fn.sum(1)

    ce_p = float(np.nan_to_num(tp_eg / (tp_eg + fp_eg)).mean())
    ce_r = float(np.nan_to_num(tp_eg / (tp_eg + fn_eg)).mean())
    ce_f1 = float(np.nan_to_num(tp_eg / (tp_eg + 0.5 * (fp_eg + fn_eg))).mean())

    tp_cls = tp.sum(0)
    fp_cls = fp.sum(0)
    fn_cls = fn.sum(0)
    per_disease = []
    for i, name in enumerate(CONDITIONS_14):
        p_c = float(np.nan_to_num(tp_cls[i] / (tp_cls[i] + fp_cls[i])))
        r_c = float(np.nan_to_num(tp_cls[i] / (tp_cls[i] + fn_cls[i])))
        f1_c = float(np.nan_to_num(tp_cls[i] / (tp_cls[i] + 0.5 * (fp_cls[i] + fn_cls[i]))))
        per_disease.append(
            {
                "idx": i,
                "disease": name,
                "gt_pos": int(gt_pos[:, i].sum()),
                "pred_pos": int(res_pos[:, i].sum()),
                "precision": p_c,
                "recall": r_c,
                "f1": f1_c,
            }
        )

    return {
        "nlg": {k: float(v) for k, v in nlg.items()},
        "ce": {
            "ce_precision": ce_p,
            "ce_recall": ce_r,
            "ce_f1": ce_f1,
            "ce_num_examples": float(len(res)),
            "macro_f1": float(np.mean([r["f1"] for r in per_disease])),
        },
        "per_disease": per_disease,
    }, gt_chexbert_cache


def main() -> None:
    os.chdir(PROMPTMRG_ROOT)
    sys.path.insert(0, str(PROMPTMRG_ROOT))

    from dataset import create_dataset
    from models.blip import SCORES, blip_decoder
    from modules.metrics import compute_scores
    from modules.metrics_clinical import CheXbertMetrics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt_dir",
        type=Path,
        default=PROMPTMRG_ROOT
        / "results/promptmrg_rad_dino_dq_ablation_2026-12-15/rad_dino_dq_e1_native_cls_longitudinal",
    )
    parser.add_argument(
        "--ann_path",
        type=Path,
        default=PROMPTMRG_ROOT
        / "data/mimic_cxr/annotations/mimic_annotation_promptmrg_longitudinal.json",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROMPTMRG_ROOT / "results/analysis_dq_e1_logit_calibration_2026-12-16",
    )
    parser.add_argument("--encode_batch_size", type=int, default=64)
    parser.add_argument("--decode_batch_size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(456789)
    np.random.seed(456789)

    # 1. Compare base_probs.json vs Longitudinal train distribution
    with open("data/mimic_cxr/base_probs.json", "r", encoding="utf-8") as f:
        raw_base_probs = np.array(json.load(f), dtype=np.float64)
    base_probs_norm = raw_base_probs / np.max(raw_base_probs)

    ann_data = json.load(open(args.ann_path, "r", encoding="utf-8"))
    train_labels = np.array([a["labels"][:14] for a in ann_data["train"]], dtype=np.int64)
    val_labels_json = np.array([a["labels"][:14] for a in ann_data["val"]], dtype=np.int64)
    test_labels_json = np.array([a["labels"][:14] for a in ann_data["test"]], dtype=np.int64)

    long_pos_counts = (train_labels == 1).sum(axis=0).astype(np.float64)
    long_base_probs_norm = long_pos_counts / np.max(long_pos_counts)
    long_pos_rates = long_pos_counts / len(train_labels)
    val_pos_rates = (val_labels_json == 1).mean(axis=0)
    test_pos_rates = (test_labels_json == 1).mean(axis=0)

    print("=== Prior Comparison: base_probs.json (full MIMIC) vs Longitudinal Train ===")
    print(f"{'Idx':>2} {'Disease':<28} {'base_norm':>9} {'long_norm':>9} {'ratio(L/B)':>10} | {'Tr_Pos%':>7} {'Va_Pos%':>7} {'Te_Pos%':>7}")
    prior_comparison = []
    for i, name in enumerate(CONDITIONS_14):
        ratio = long_base_probs_norm[i] / max(base_probs_norm[i], 1e-8)
        print(
            f"{i:2d} {name:<28} {base_probs_norm[i]:9.4f} {long_base_probs_norm[i]:9.4f} {ratio:10.3f} | "
            f"{long_pos_rates[i]*100:6.2f}% {val_pos_rates[i]*100:6.2f}% {test_pos_rates[i]*100:6.2f}%"
        )
        prior_comparison.append(
            {
                "idx": i,
                "disease": name,
                "base_probs_norm": float(base_probs_norm[i]),
                "long_base_probs_norm": float(long_base_probs_norm[i]),
                "train_pos_rate": float(long_pos_rates[i]),
                "val_pos_rate": float(val_pos_rates[i]),
                "test_pos_rate": float(test_pos_rates[i]),
            }
        )

    # 2. Load datasets & DQ-E1 model
    vis_cfg = unwrap_cfg(args.ckpt_dir / "visual_backbone_config.json", "visual_backbone")
    dq_cfg = unwrap_cfg(args.ckpt_dir / "disease_query_config.json", "disease_query")

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})
    tokenizer.add_tokens(["[BLA]", "[POS]", "[NEG]", "[UNC]"])

    model_args = argparse.Namespace(
        image_dir="data/mimic_cxr/images/",
        ann_path=str(args.ann_path),
        image_size=224,
        dataset_name="mimic_cxr",
        clip_k=21,
        retrieval_source="clip",
        clip_features_path=None,
    )
    _, val_ds, test_ds = create_dataset("generation_mimic_cxr", tokenizer, model_args, visual_cfg=vis_cfg)
    val_loader = DataLoader(val_ds, batch_size=args.encode_batch_size, shuffle=False, num_workers=8, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.encode_batch_size, shuffle=False, num_workers=8, pin_memory=True)

    prompt_temp = " ".join(["[BLA]"] * 18) + " "
    model = blip_decoder(
        model_args,
        tokenizer=tokenizer,
        image_size=model_args.image_size,
        prompt=prompt_temp,
        visual_cfg=vis_cfg,
        disease_query_cfg=dq_cfg,
    )
    state = load_clean_state_dict(args.ckpt_dir / "model_best.pth")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"\n[load] missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"Mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
    model = model.to(device).eval()

    # 3. Encode val & test once
    t0 = time.monotonic()
    val_logits, val_gts, _val_caps, _ = encode_split(model, val_loader, device, cache_embeds=False)
    test_logits, test_gts, test_captions, test_embeds = encode_split(model, test_loader, device, cache_embeds=True)
    print(
        f"[encode] val={val_logits.shape}, test={test_logits.shape}, embeds={tuple(test_embeds.shape)} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # Free visual encoder & DQ modules before CheXbert / beam3 decoding
    model.visual_encoder = None
    model.vision_proj = None
    model.memory = None
    model.cls_head = None
    model.disease_query = None
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Fit calibration methods strictly on VAL (737)
    zero_bias = np.zeros(14, dtype=np.float32)
    global_bias, best_global_delta = fit_global_pos_bias(val_logits, val_gts)
    la_orig_bias, best_la_orig_alpha = fit_logit_adj_alpha(val_logits, val_gts, base_probs_norm)
    la_long_bias, best_la_long_alpha = fit_logit_adj_alpha(val_logits, val_gts, long_base_probs_norm)
    per_reg_bias = fit_per_disease_pos_bias(val_logits, val_gts, lambda_reg=0.01, init_bias=global_bias)
    per_unreg_bias = fit_per_disease_pos_bias(val_logits, val_gts, lambda_reg=0.0, init_bias=global_bias)

    methods = [
        ("raw", zero_bias, {"desc": "Uncalibrated DQ-E1 baseline"}),
        ("global_pos_bias", global_bias, {"delta": best_global_delta}),
        ("logit_adj_alpha", la_orig_bias, {"alpha": best_la_orig_alpha, "source": "base_probs.json"}),
        ("logit_adj_long_alpha", la_long_bias, {"alpha": best_la_long_alpha, "source": "longitudinal_train"}),
        ("per_disease_reg0.01", per_reg_bias, {"lambda_reg": 0.01, "deltas": [round(float(x), 4) for x in per_reg_bias]}),
        ("per_disease_unreg", per_unreg_bias, {"lambda_reg": 0.0, "deltas": [round(float(x), 4) for x in per_unreg_bias]}),
    ]

    print("\n=== Prompt-Branch Calibration Results (Fit strictly on Val N=737 -> Eval on Test N=2058) ===")
    print(f"{'Method':<22} | {'Val_ExF1':>8} {'Val_P':>6} {'Val_R':>6} {'Val_mF1':>7} | {'Test_ExF1':>9} {'Test_P':>7} {'Test_R':>7} {'Test_MiF1':>9} {'Test_MaF1':>9}")
    prompt_results: Dict[str, Any] = {}
    for m_name, bias, meta in methods:
        val_pred = apply_pos_bias(val_logits, bias)[:, :14]
        test_pred = apply_pos_bias(test_logits, bias)[:, :14]
        val_m = compute_prompt_metrics(val_pred, val_gts)
        test_m = compute_prompt_metrics(test_pred, test_gts)
        prompt_results[m_name] = {
            "meta": meta,
            "bias": [float(x) for x in bias],
            "val": val_m,
            "test": test_m,
        }
        print(
            f"{m_name:<22} | {val_m['example_f1']:8.4f} {val_m['example_precision']:6.4f} {val_m['example_recall']:6.4f} {val_m['macro_f1']:7.4f} | "
            f"{test_m['example_f1']:9.4f} {test_m['example_precision']:7.4f} {test_m['example_recall']:7.4f} {test_m['micro_f1']:9.4f} {test_m['macro_f1']:9.4f}"
        )

    # Pick best 1-param method among A/B by Val Example-F1
    one_param_candidates = ["global_pos_bias", "logit_adj_alpha", "logit_adj_long_alpha"]
    best_one_param = max(one_param_candidates, key=lambda k: prompt_results[k]["val"]["example_f1"])
    print(f"\n[selection] Best 1-param method on Val: {best_one_param} (Val ExF1={prompt_results[best_one_param]['val']['example_f1']:.4f})")
    print("[per_disease_reg0.01 deltas]:", dict(zip(CONDITIONS_14, [round(float(x), 3) for x in per_reg_bias])))

    # 5. End-to-End Report Generation on Test (N=2058, beam=3)
    kv_wrappers = install_cross_kv_caches(model.text_decoder)
    patch_kv_cache_for_generation(model.text_decoder)
    chexbert_metrics = CheXbertMetrics("./checkpoints/stanford/chexbert/chexbert.pth", args.decode_batch_size, device)

    e2e_methods = ["raw", best_one_param, "per_disease_reg0.01"]
    # Deduplicate preserving order
    e2e_methods = list(dict.fromkeys(e2e_methods))

    e2e_results: Dict[str, Any] = {}
    gt_cb_cache = None

    print("\n=== End-to-End Report Generation on Test (N=2058, beam_size=3) ===")
    for m_name in e2e_methods:
        bias = np.array(prompt_results[m_name]["bias"], dtype=np.float32)
        pred_cls_18 = apply_pos_bias(test_logits, bias)
        prompts = [" ".join([SCORES[c] for c in row]) + " " for row in pred_cls_18.tolist()]
        print(f"  Running generation for [{m_name}]...", flush=True)
        res_reports, elapsed = generate_beam3(
            model,
            test_embeds,
            prompts,
            tokenizer,
            device,
            kv_wrappers=kv_wrappers,
            decode_batch_size=args.decode_batch_size,
        )
        metrics, gt_cb_cache = evaluate_generated_reports(
            test_captions, res_reports, compute_scores, chexbert_metrics, gt_chexbert_cache=gt_cb_cache
        )
        metrics["elapsed_sec"] = elapsed
        e2e_results[m_name] = metrics
        nlg = metrics["nlg"]
        ce = metrics["ce"]
        print(
            f"  -> [{m_name}] B1={nlg['BLEU_1']:.4f} B4={nlg['BLEU_4']:.4f} MET={nlg['METEOR']:.4f} "
            f"RL={nlg['ROUGE_L']:.4f} | CE_P={ce['ce_precision']:.4f} CE_R={ce['ce_recall']:.4f} "
            f"CE_F1={ce['ce_f1']:.4f} MaF1={ce['macro_f1']:.4f} ({elapsed}s)",
            flush=True,
        )

    # Save JSON summary
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "ckpt_dir": str(args.ckpt_dir),
        "prior_comparison": prior_comparison,
        "prompt_calibration": prompt_results,
        "best_one_param_on_val": best_one_param,
        "e2e_test_beam3": e2e_results,
    }
    out_file = args.output_dir / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved full summary to {out_file}", flush=True)


if __name__ == "__main__":
    main()
