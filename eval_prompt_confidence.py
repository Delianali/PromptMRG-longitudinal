import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import rankdata
from transformers import BertTokenizer

from dataset import create_dataset_test, create_loader
from models.blip import blip_decoder
from models.rad_dino_visual import add_visual_backbone_args, resolve_visual_backbone_config
from modules.chexbert import CheXbert
from modules.metrics_clinical import CONDITIONS


QUARTILE_LABELS = ["Low", "Medium-Low", "Medium-High", "High"]
QUARTILE_SHORT = ["Low", "Med-Low", "Med-High", "High"]
CLASS_NAMES = ["BLA", "POS", "NEG", "UNC"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment 4: Prompt confidence vs. classifier accuracy, prompt following, visual correction, and calibration."
    )
    parser.add_argument("--image_dir", type=str, default="data/mimic_cxr/images/")
    parser.add_argument("--ann_path", type=str, default="data/mimic_cxr/mimic_annotation_promptmrg.json")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--dataset_name", type=str, default="mimic_cxr", choices=["iu_xray", "mimic_cxr"])
    parser.add_argument("--threshold", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--load_pretrained", type=str, default=None)
    parser.add_argument("--chexbert_path", type=str, default="./checkpoints/stanford/chexbert/chexbert.pth")
    parser.add_argument("--beam_size", type=int, default=3)
    parser.add_argument("--gen_max_len", type=int, default=150)
    parser.add_argument("--gen_min_len", type=int, default=100)
    parser.add_argument("--clip_k", type=int, default=21)
    parser.add_argument("--retrieval_source", type=str, default="clip", choices=["clip", "medclip"])
    parser.add_argument("--clip_features_path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--predictions_jsonl",
        type=str,
        default=None,
        help="Optional existing test_predictions.jsonl (id, gt, pred). Skips beam search when provided.",
    )
    parser.add_argument(
        "--cache_npz",
        type=str,
        default=None,
        help="Optional existing prompt_confidence_cache.npz to skip inference and recompute stats/plots.",
    )
    parser.add_argument("--output_dir", type=str, default="results/prompt_confidence")
    parser.add_argument("--title", type=str, default="PromptMRG Prompt Confidence Analysis")
    parser.add_argument("--n_calibration_bins", type=int, default=10)
    add_visual_backbone_args(parser)
    return parser.parse_args()


def load_predictions_jsonl(jsonl_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_chexbert_batched(
    chexbert: CheXbert, reports: List[str], batch_size: int
) -> np.ndarray:
    preds: List[np.ndarray] = []
    for start in range(0, len(reports), batch_size):
        chunk = list(reports[start : start + batch_size])
        out = chexbert(chunk).detach().cpu().numpy().astype(np.int64)
        preds.append(out)
    return np.concatenate(preds, axis=0)


def collect_model_outputs(args: argparse.Namespace) -> Dict[str, np.ndarray]:
    if not args.load_pretrained:
        raise ValueError("--load_pretrained is required when --cache_npz is not supplied.")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    visual_cfg = resolve_visual_backbone_config(args)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})
    tokenizer.add_tokens(["[BLA]", "[POS]", "[NEG]", "[UNC]"])

    print("Creating test dataset...")
    test_dataset = create_dataset_test(
        f"generation_{args.dataset_name}", tokenizer, args, visual_cfg=visual_cfg
    )
    test_loader = create_loader(
        [test_dataset],
        [None],
        batch_size=[args.batch_size],
        num_workers=[args.num_workers],
        is_trains=[False],
        collate_fns=[None],
    )[0]

    use_cached_preds = args.predictions_jsonl is not None
    gts_list: List[str] = []
    preds_list: List[str] = []
    if use_cached_preds:
        pred_rows = load_predictions_jsonl(args.predictions_jsonl)
        if len(pred_rows) != len(test_dataset):
            raise ValueError(
                f"Length mismatch: predictions_jsonl has {len(pred_rows)}, dataset has {len(test_dataset)}"
            )
        for idx, (ann_row, pred_row) in enumerate(zip(test_dataset.ann, pred_rows)):
            if str(ann_row.get("id")) != str(pred_row.get("id")):
                raise ValueError(
                    f"ID mismatch at index {idx}: dataset={ann_row.get('id')} vs jsonl={pred_row.get('id')}"
                )
        gts_list = [str(r["gt"]) for r in pred_rows]
        preds_list = [str(r["pred"]) for r in pred_rows]
        print(f"Verified {len(pred_rows)} aligned predictions from {args.predictions_jsonl}; skipping beam search.")

    labels_temp = ["[BLA]"] * 18
    prompt_temp = " ".join(labels_temp) + " "
    model = blip_decoder(
        args,
        tokenizer,
        image_size=args.image_size,
        prompt=prompt_temp,
        visual_cfg=visual_cfg,
    )
    state_dict = torch.load(args.load_pretrained, map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print(f"Loaded model checkpoint from {args.load_pretrained}")

    captured_logits: List[torch.Tensor] = []
    hook_handle = None
    if not use_cached_preds:
        def _cls_hook(_module, _inp, out):
            captured_logits.append(out.detach().cpu())

        hook_handle = model.cls_head.register_forward_hook(_cls_hook)

    all_probs: List[np.ndarray] = []
    all_ann_labels: List[np.ndarray] = []

    with torch.no_grad():
        for batch_idx, (images, captions, cls_labels, clip_memory) in enumerate(test_loader):
            images = images.to(device, non_blocking=True)
            clip_memory = clip_memory.to(device, non_blocking=True)
            all_ann_labels.append(cls_labels.numpy().astype(np.int64)[:, :14])

            if use_cached_preds:
                _, avg_embeds = model.visual_encoder(images)
                cm = torch.permute(clip_memory, (1, 0, 2))
                query_embed = model.vision_proj(avg_embeds)
                hs = model.memory(cm, None, query_embed.unsqueeze(0), None)
                hs = hs.squeeze(0).squeeze(1)
                fused = torch.cat((avg_embeds, hs), 1)
                raw_logits = model.cls_head(fused)
                probs = F.softmax(raw_logits.view(-1, 4, 18), dim=1)[:, :, :14].permute(0, 2, 1)
                all_probs.append(probs.cpu().numpy().astype(np.float32))
            else:
                captured_logits.clear()
                reports, _, _ = model.generate(
                    images,
                    clip_memory,
                    sample=False,
                    num_beams=args.beam_size,
                    max_length=args.gen_max_len,
                    min_length=args.gen_min_len,
                )
                raw_logits = captured_logits[0]
                probs = F.softmax(raw_logits.view(-1, 4, 18), dim=1)[:, :, :14].permute(0, 2, 1)
                all_probs.append(probs.numpy().astype(np.float32))
                preds_list.extend(reports)
                gts_list.extend(list(captions))

            if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(test_loader):
                print(f"Classifier inference: {batch_idx + 1}/{len(test_loader)} batches")

    if hook_handle is not None:
        hook_handle.remove()

    probs_arr = np.concatenate(all_probs, axis=0)
    y_ann_arr = np.concatenate(all_ann_labels, axis=0)
    y_cls_arr = probs_arr.argmax(axis=-1).astype(np.int64)

    print("Running CheXbert on ground-truth and generated reports...")
    chexbert = CheXbert(args.chexbert_path, device).to(device)
    y_gt_chex = run_chexbert_batched(chexbert, gts_list, args.batch_size)
    y_rep_chex = run_chexbert_batched(chexbert, preds_list, args.batch_size)

    return {
        "probs": probs_arr,
        "y_cls": y_cls_arr,
        "y_gt": y_gt_chex,
        "y_rep": y_rep_chex,
        "y_ann": y_ann_arr,
    }


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores, method="average")
    auc = (ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_calibration(
    conf: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> Dict[str, Any]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    ece = 0.0
    total = len(conf)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_conf = float(conf[mask].mean())
            acc = float(correct[mask].mean())
            ece += (cnt / total) * abs(acc - mean_conf)
            bins.append(
                {
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "count": cnt,
                    "mean_conf": mean_conf,
                    "accuracy": acc,
                }
            )
        else:
            bins.append(
                {
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "count": 0,
                    "mean_conf": None,
                    "accuracy": None,
                }
            )
    return {"ece": float(ece), "bins": bins}


def compute_quartile_stats(
    scores: np.ndarray,
    y_cls: np.ndarray,
    y_gt: np.ndarray,
    y_rep: np.ndarray,
) -> List[Dict[str, Any]]:
    order = np.argsort(scores, kind="mergesort")
    chunks = np.array_split(order, 4)
    rows: List[Dict[str, Any]] = []
    for label, idx in zip(QUARTILE_LABELS, chunks):
        if len(idx) == 0:
            continue
        s_q = scores[idx]
        cls_q = y_cls[idx]
        gt_q = y_gt[idx]
        rep_q = y_rep[idx]

        cls_correct = cls_q == gt_q
        err_mask = ~cls_correct
        n_err = int(err_mask.sum())

        rows.append(
            {
                "group": label,
                "count": int(len(idx)),
                "conf_min": float(s_q.min()),
                "conf_max": float(s_q.max()),
                "conf_mean": float(s_q.mean()),
                "cls_acc": float(cls_correct.mean()),
                "prompt_follow": float((rep_q == cls_q).mean()),
                "visual_correction": float((rep_q[err_mask] == gt_q[err_mask]).mean())
                if n_err > 0
                else None,
                "blind_follow_err": float((rep_q[err_mask] == cls_q[err_mask]).mean())
                if n_err > 0
                else None,
                "n_errors": n_err,
                "report_acc": float((rep_q == gt_q).mean()),
            }
        )
    return rows


def analyze_cache(data: Dict[str, np.ndarray], n_bins: int = 10) -> Dict[str, Any]:
    probs = data["probs"].reshape(-1, 4)
    y_cls = data["y_cls"].reshape(-1)
    y_gt = data["y_gt"].reshape(-1)
    y_rep = data["y_rep"].reshape(-1)

    sorted_probs = np.sort(probs, axis=-1)
    max_prob = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]

    subsets = {
        "all": np.ones(len(y_cls), dtype=bool),
        "non_bla": y_cls != 0,
        "pos_only": y_cls == 1,
    }

    summary: Dict[str, Any] = {
        "num_studies": int(data["probs"].shape[0]),
        "num_predictions": int(len(y_cls)),
        "class_distribution": {
            CLASS_NAMES[c]: int((y_cls == c).sum()) for c in range(4)
        },
        "subsets": {},
    }

    for name, mask in subsets.items():
        yc = y_cls[mask]
        yg = y_gt[mask]
        yr = y_rep[mask]
        mp = max_prob[mask]
        mg = margin[mask]
        correct = yc == yg
        err = ~correct
        n_err = int(err.sum())

        summary["subsets"][name] = {
            "count": int(mask.sum()),
            "overall": {
                "cls_acc": float(correct.mean()),
                "prompt_follow": float((yr == yc).mean()),
                "visual_correction": float((yr[err] == yg[err]).mean()) if n_err > 0 else None,
                "blind_follow_err": float((yr[err] == yc[err]).mean()) if n_err > 0 else None,
                "n_errors": n_err,
                "report_acc": float((yr == yg).mean()),
                "auroc_max_prob": compute_auroc(mp, correct),
                "auroc_margin": compute_auroc(mg, correct),
                "calibration": compute_calibration(mp, correct, n_bins=n_bins),
            },
            "quartiles_max_prob": compute_quartile_stats(mp, yc, yg, yr),
            "quartiles_margin": compute_quartile_stats(mg, yc, yg, yr),
        }
    return summary


def fmt_pct(val: Optional[float]) -> str:
    return "-" if val is None else f"{val * 100:.2f}%"


def format_markdown_report(summary: Dict[str, Any], title: str) -> str:
    lines: List[str] = [
        f"# {title}",
        "",
        f"- Total studies: **{summary['num_studies']}** | Total `(study, condition)` pairs: **{summary['num_predictions']}**",
        "- Classifier predicted class counts: "
        + ", ".join(f"`{k}`={v}" for k, v in summary["class_distribution"].items()),
        "",
    ]

    subset_titles = [
        ("all", "Subset A: All Predictions (4-Class, includes [BLA])"),
        ("non_bla", "Subset B: Non-[BLA] Predictions (y_cls != [BLA])"),
        ("pos_only", "Subset C: Positive Predictions Only (y_cls == [POS])"),
    ]

    for key, heading in subset_titles:
        sub = summary["subsets"][key]
        ov = sub["overall"]
        cal = ov["calibration"]
        lines.extend(
            [
                f"## {heading} (n={sub['count']})",
                "",
                f"- Overall Cls Acc: **{fmt_pct(ov['cls_acc'])}** | Prompt Follow: **{fmt_pct(ov['prompt_follow'])}** | "
                f"Visual Correction (on {ov['n_errors']} errs): **{fmt_pct(ov['visual_correction'])}** | "
                f"Blind-Follow Err: **{fmt_pct(ov['blind_follow_err'])}** | Report Acc: **{fmt_pct(ov['report_acc'])}**",
                f"- ECE (10 bins): **{cal['ece']:.4f}** | Error-Detection AUROC (Max-Prob): **{ov['auroc_max_prob']:.4f}** | "
                f"AUROC (Top1-Top2 Margin): **{ov['auroc_margin']:.4f}**",
                "",
                "### Grouped by Max-Prob Quartiles",
                "",
                "| Confidence | Range | N | Cls Acc | Prompt Follow | Visual Correction (Errs) | Blind-Follow Err | Report Acc |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in sub["quartiles_max_prob"]:
            rng = f"[{row['conf_min']:.3f}, {row['conf_max']:.3f}]"
            vc = f"{fmt_pct(row['visual_correction'])} ({row['n_errors']})"
            lines.append(
                f"| {row['group']} | {rng} | {row['count']} | {fmt_pct(row['cls_acc'])} | "
                f"{fmt_pct(row['prompt_follow'])} | {vc} | {fmt_pct(row['blind_follow_err'])} | {fmt_pct(row['report_acc'])} |"
            )

        lines.extend(
            [
                "",
                "### Grouped by Top1-Top2 Margin Quartiles",
                "",
                "| Margin Group | Range | N | Cls Acc | Prompt Follow | Visual Correction (Errs) | Blind-Follow Err | Report Acc |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in sub["quartiles_margin"]:
            rng = f"[{row['conf_min']:.3f}, {row['conf_max']:.3f}]"
            vc = f"{fmt_pct(row['visual_correction'])} ({row['n_errors']})"
            lines.append(
                f"| {row['group']} | {rng} | {row['count']} | {fmt_pct(row['cls_acc'])} | "
                f"{fmt_pct(row['prompt_follow'])} | {vc} | {fmt_pct(row['blind_follow_err'])} | {fmt_pct(row['report_acc'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def _load_font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _draw_text_center(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int],
    anchor: str = "mm",
) -> None:
    draw.text((x, y), text, font=font, fill=fill, anchor=anchor)


def _draw_marker(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: float,
    kind: str,
    color: Tuple[int, int, int],
) -> None:
    if kind == "circle":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(255, 255, 255), width=3)
    elif kind == "square":
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=color, outline=(255, 255, 255), width=3)
    elif kind == "diamond":
        pts = [(cx, cy - r * 1.25), (cx + r * 1.25, cy), (cx, cy + r * 1.25), (cx - r * 1.25, cy)]
        draw.polygon(pts, fill=color, outline=(255, 255, 255))
    elif kind == "triangle":
        pts = [(cx, cy - r * 1.25), (cx + r * 1.15, cy + r * 0.95), (cx - r * 1.15, cy + r * 0.95)]
        draw.polygon(pts, fill=color, outline=(255, 255, 255))


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: Tuple[int, int, int],
    width: int = 4,
    dash: int = 18,
    gap: int = 12,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if dist == 0:
        return
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    cur = 0.0
    while cur < dist:
        nxt = min(cur + dash, dist)
        draw.line(
            (x0 + dx * cur, y0 + dy * cur, x0 + dx * nxt, y0 + dy * nxt),
            fill=color,
            width=width,
        )
        cur += dash + gap


def _draw_label_with_bg(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int],
    S: int,
) -> None:
    bbox = draw.textbbox((x, y), text, font=font, anchor="mm")
    pad_x, pad_y = 4 * S, 2 * S
    draw.rounded_rectangle(
        (bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y),
        radius=4 * S,
        fill=(255, 255, 255),
    )
    draw.text((x, y), text, font=font, fill=fill, anchor="mm")


def render_plot(summary: Dict[str, Any], out_path: str, title: str) -> None:
    # 2x supersampled canvas for crisp anti-aliased rendering (final 2460x900)
    S = 2
    W, H = 2460 * S, 900 * S
    bg = (255, 255, 255)
    fg = (30, 35, 45)
    muted = (110, 118, 130)
    grid_col = (226, 232, 240)
    axis_col = (75, 85, 99)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(True, 26 * S)
    f_sub = _load_font(True, 18 * S)
    f_axis = _load_font(False, 14 * S)
    f_axis_b = _load_font(True, 15 * S)
    f_val = _load_font(True, 13 * S)
    f_leg = _load_font(False, 15 * S)

    _draw_text_center(draw, W / 2, 34 * S, title, f_title, fg, anchor="mm")

    series_spec = [
        ("prompt_follow", "Decoder Prompt Following Rate", (31, 119, 180), "circle"),
        ("cls_acc", "Classifier Accuracy", (214, 39, 40), "square"),
        ("report_acc", "Final Report Accuracy", (44, 160, 44), "diamond"),
        ("visual_correction", "Visual Correction Rate (on Errors)", (255, 127, 14), "triangle"),
    ]

    # Shared legend strip below title
    legend_y = 76 * S
    leg_items_w = [340 * S, 240 * S, 270 * S, 360 * S]
    total_leg_w = sum(leg_items_w)
    lx = (W - total_leg_w) / 2
    for (_, label, col, marker), item_w in zip(series_spec, leg_items_w):
        draw.line((lx, legend_y, lx + 40 * S, legend_y), fill=col, width=4 * S)
        _draw_marker(draw, lx + 20 * S, legend_y, 7 * S, marker, col)
        draw.text((lx + 52 * S, legend_y), label, font=f_leg, fill=fg, anchor="lm")
        lx += item_w

    panel_w = 680 * S
    panel_h = 590 * S
    gap_x = 85 * S
    left_margin = 135 * S
    top_margin = 148 * S

    quartile_panels = [
        ("all", "Panel A: All Predictions (4-Class, Max-Prob Quartiles)"),
        ("non_bla", "Panel B: Non-[BLA] Predictions (Max-Prob Quartiles)"),
    ]

    for p_idx, (sub_key, sub_title) in enumerate(quartile_panels):
        px0 = left_margin + p_idx * (panel_w + gap_x)
        py0 = top_margin
        px1 = px0 + panel_w
        py1 = py0 + panel_h

        _draw_text_center(draw, (px0 + px1) / 2, py0 - 34 * S, sub_title, f_sub, fg, anchor="mm")

        # Grid & Y ticks
        for pct in [0, 20, 40, 60, 80, 100]:
            yy = py1 - (pct / 100.0) * panel_h
            draw.line((px0, yy, px1, yy), fill=grid_col, width=2 * S)
            draw.text((px0 - 12 * S, yy), f"{pct}%", font=f_axis, fill=muted, anchor="rm")

        draw.line((px0, py0, px0, py1), fill=axis_col, width=2 * S)
        draw.line((px0, py1, px1, py1), fill=axis_col, width=2 * S)

        rows = summary["subsets"][sub_key]["quartiles_max_prob"]
        xs = [px0 + (0.12 + 0.76 * (i / 3.0)) * panel_w for i in range(len(rows))]

        for i, row in enumerate(rows):
            xx = xs[i]
            draw.line((xx, py0, xx, py1), fill=(242, 244, 248), width=2 * S)
            _draw_text_center(draw, xx, py1 + 22 * S, QUARTILE_SHORT[i], f_axis_b, fg, anchor="mm")
            _draw_text_center(
                draw,
                xx,
                py1 + 44 * S,
                f"[{row['conf_min']:.2f}-{row['conf_max']:.2f}]",
                f_axis,
                muted,
                anchor="mm",
            )
            _draw_text_center(
                draw, xx, py1 + 64 * S, f"n={row['count']}", f_axis, muted, anchor="mm"
            )

        _draw_text_center(
            draw, (px0 + px1) / 2, py1 + 96 * S, "Classifier Confidence Quartile (Max Softmax Prob)", f_axis_b, fg, anchor="mm"
        )
        if p_idx == 0:
            draw.text((px0 - 92 * S, (py0 + py1) / 2), "Rate (%)", font=f_axis_b, fill=fg, anchor="mm")

        for field, _, col, marker in series_spec:
            pts: List[Tuple[float, float]] = []
            for i, row in enumerate(rows):
                val = row[field]
                if val is None:
                    continue
                yy = py1 - val * panel_h
                pts.append((xs[i], yy))
            for k in range(len(pts) - 1):
                draw.line((pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]), fill=col, width=4 * S)
            for xx, yy in pts:
                _draw_marker(draw, xx, yy, 7 * S, marker, col)

        # Collision-free semantic label placement per quartile column
        for i, row in enumerate(rows):
            xx = xs[i]
            y_pf = py1 - row["prompt_follow"] * panel_h
            y_cls = py1 - row["cls_acc"] * panel_h
            y_rep = py1 - row["report_acc"] * panel_h
            y_vc = py1 - row["visual_correction"] * panel_h if row["visual_correction"] is not None else None

            # Always place Prompt Follow above its curve (inside/above top margin safely)
            _draw_label_with_bg(draw, xx, y_pf - 18 * S, f"{row['prompt_follow'] * 100:.1f}%", f_val, (31, 119, 180), S)

            # Visual Correction always above its curve
            if y_vc is not None:
                _draw_label_with_bg(draw, xx, y_vc - 18 * S, f"{row['visual_correction'] * 100:.1f}%", f_val, (255, 127, 14), S)

            # Classifier Acc & Report Acc track closely: place higher one above, lower one below,
            # and if too close to Prompt Follow (e.g., Panel A High), nudge left/below.
            if y_cls <= y_rep:
                hi_y, hi_txt, hi_col = y_cls, f"{row['cls_acc'] * 100:.1f}%", (214, 39, 40)
                lo_y, lo_txt, lo_col = y_rep, f"{row['report_acc'] * 100:.1f}%", (44, 160, 44)
            else:
                hi_y, hi_txt, hi_col = y_rep, f"{row['report_acc'] * 100:.1f}%", (44, 160, 44)
                lo_y, lo_txt, lo_col = y_cls, f"{row['cls_acc'] * 100:.1f}%", (214, 39, 40)

            hi_label_y = hi_y - 22 * S
            if abs(hi_label_y - y_pf) < 22 * S:
                # Near top-right where prompt_follow is close above cls_acc, offset hi_label to the left of marker
                _draw_label_with_bg(draw, xx - 38 * S, hi_y - 2 * S, hi_txt, f_val, hi_col, S)
            else:
                _draw_label_with_bg(draw, xx, hi_label_y, hi_txt, f_val, hi_col, S)

            _draw_label_with_bg(draw, xx, lo_y + 24 * S, lo_txt, f_val, lo_col, S)

    # Panel C: Calibration Reliability Diagram
    px0 = left_margin + 2 * (panel_w + gap_x)
    py0 = top_margin
    px1 = px0 + panel_w
    py1 = py0 + panel_h
    _draw_text_center(draw, (px0 + px1) / 2, py0 - 34 * S, "Panel C: Reliability Diagram (10 Bins)", f_sub, fg, anchor="mm")

    for pct in [0, 20, 40, 60, 80, 100]:
        yy = py1 - (pct / 100.0) * panel_h
        xx = px0 + (pct / 100.0) * panel_w
        draw.line((px0, yy, px1, yy), fill=grid_col, width=2 * S)
        draw.line((xx, py0, xx, py1), fill=grid_col, width=2 * S)
        draw.text((px0 - 12 * S, yy), f"{pct}%", font=f_axis, fill=muted, anchor="rm")
        _draw_text_center(draw, xx, py1 + 22 * S, f"{pct}%", font=f_axis, fill=muted, anchor="mm")

    draw.line((px0, py0, px0, py1), fill=axis_col, width=2 * S)
    draw.line((px0, py1, px1, py1), fill=axis_col, width=2 * S)
    _draw_dashed_line(draw, (px0, py1), (px1, py0), (140, 150, 165), width=3 * S)

    _draw_text_center(draw, (px0 + px1) / 2, py1 + 60 * S, "Mean Predicted Confidence (%)", f_axis_b, fg, anchor="mm")

    cal_specs = [
        ("all", "All Predictions", (31, 119, 180), "circle"),
        ("non_bla", "Non-[BLA] Predictions", (214, 39, 40), "square"),
    ]
    for sub_key, label, col, marker in cal_specs:
        bins = summary["subsets"][sub_key]["overall"]["calibration"]["bins"]
        pts = [
            (px0 + b["mean_conf"] * panel_w, py1 - b["accuracy"] * panel_h)
            for b in bins
            if b["count"] > 0 and b["mean_conf"] is not None
        ]
        for k in range(len(pts) - 1):
            draw.line((pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]), fill=col, width=4 * S)
        for xx, yy in pts:
            _draw_marker(draw, xx, yy, 6 * S, marker, col)

    # Callout box in Panel C (top-left inside plot)
    box_x0, box_y0 = px0 + 18 * S, py0 + 18 * S
    box_x1, box_y1 = px0 + 385 * S, py0 + 165 * S
    draw.rectangle((box_x0, box_y0, box_x1, box_y1), fill=(248, 250, 252), outline=(203, 213, 225), width=2 * S)

    all_ov = summary["subsets"]["all"]["overall"]
    nb_ov = summary["subsets"]["non_bla"]["overall"]
    callout_lines = [
        ("All (blue):   ECE={:.4f}, AUROC={:.3f}".format(all_ov["calibration"]["ece"], all_ov["auroc_max_prob"] or 0.0), (31, 119, 180)),
        ("Non-BLA (red): ECE={:.4f}, AUROC={:.3f}".format(nb_ov["calibration"]["ece"], nb_ov["auroc_max_prob"] or 0.0), (214, 39, 40)),
        ("POS-only:     ECE={:.4f}, AUROC={:.3f}".format(
            summary["subsets"]["pos_only"]["overall"]["calibration"]["ece"],
            summary["subsets"]["pos_only"]["overall"]["auroc_max_prob"] or 0.0,
        ), (100, 116, 139)),
        ("Dashed line: Perfect calibration (y = x)", (110, 118, 130)),
    ]
    for idx, (text, col) in enumerate(callout_lines):
        draw.text((box_x0 + 14 * S, box_y0 + (22 + idx * 32) * S), text, font=f_axis, fill=col, anchor="lm")

    final_img = img.resize((2460, 900), Image.Resampling.LANCZOS)
    final_img.save(out_path)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_npz) if args.cache_npz else out_dir / "prompt_confidence_cache.npz"

    if args.cache_npz:
        print(f"Loading cached arrays from {cache_path}...")
        loaded = np.load(cache_path)
        data = {k: loaded[k] for k in loaded.files}
    else:
        data = collect_model_outputs(args)
        np.savez_compressed(cache_path, **data)
        print(f"Saved cache to {cache_path}")

    summary = analyze_cache(data, n_bins=args.n_calibration_bins)
    summary_path = out_dir / "prompt_confidence_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_md = format_markdown_report(summary, args.title)
    report_path = out_dir / "prompt_confidence_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    plot_path = out_dir / "prompt_confidence_curves.png"
    render_plot(summary, str(plot_path), args.title)

    print(f"Saved summary JSON: {summary_path}")
    print(f"Saved report Markdown: {report_path}")
    print(f"Saved figure PNG: {plot_path}")
    print()
    print(report_md)


if __name__ == "__main__":
    main()
