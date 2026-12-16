import argparse
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.disease_query import (
    DiseaseQueryHead,
    add_disease_query_args,
    resolve_disease_query_config,
)


CONFIG_EXPECTATIONS = {
    "configs/rad_dino_dq_e1_native_cls.json": {
        "enabled": True,
        "patch_source": "native",
        "use_self_attn": True,
        "retrieval_fusion": "global_concat",
        "inject_to_decoder": False,
        "expected_patches": 1369,
    },
    "configs/rad_dino_dq_e2_native_dec.json": {
        "enabled": True,
        "patch_source": "native",
        "use_self_attn": True,
        "retrieval_fusion": "global_concat",
        "inject_to_decoder": True,
        "expected_patches": 1369,
    },
    "configs/rad_dino_dq_e3_compressed_cls.json": {
        "enabled": True,
        "patch_source": "compressed",
        "use_self_attn": True,
        "retrieval_fusion": "global_concat",
        "inject_to_decoder": False,
        "expected_patches": 196,
    },
    "configs/rad_dino_dq_e4a_noself_cls.json": {
        "enabled": True,
        "patch_source": "native",
        "use_self_attn": False,
        "retrieval_fusion": "global_concat",
        "inject_to_decoder": False,
        "expected_patches": 1369,
    },
    "configs/rad_dino_dq_e4b_per_disease_ret.json": {
        "enabled": True,
        "patch_source": "native",
        "use_self_attn": True,
        "retrieval_fusion": "per_disease",
        "inject_to_decoder": False,
        "expected_patches": 1369,
    },
}


def test_configs_and_cli_overrides() -> None:
    parser = argparse.ArgumentParser()
    add_disease_query_args(parser)
    parser.add_argument("--visual_backbone_config", type=str, default=None)

    # Default disabled
    default_cfg = resolve_disease_query_config(parser.parse_args([]))
    assert default_cfg["enabled"] is False

    # Baseline visual-only config leaves disease_query disabled
    baseline_args = parser.parse_args(
        ["--visual_backbone_config", str(REPO_ROOT / "configs/rad_dino_518.json")]
    )
    assert resolve_disease_query_config(baseline_args)["enabled"] is False

    # Combined configs resolve identically via --disease_query_config or --visual_backbone_config
    for rel_path, exp in CONFIG_EXPECTATIONS.items():
        full_path = str(REPO_ROOT / rel_path)
        cfg_dq = resolve_disease_query_config(
            parser.parse_args(["--disease_query_config", full_path])
        )
        cfg_vis = resolve_disease_query_config(
            parser.parse_args(["--visual_backbone_config", full_path])
        )
        assert cfg_dq == cfg_vis, f"Mismatch between dq and visual config loading for {rel_path}"
        for k, v in exp.items():
            if k == "expected_patches":
                continue
            assert cfg_dq[k] == v, f"{rel_path}: expected {k}={v!r}, got {cfg_dq[k]!r}"

    # CLI overrides take precedence
    override_args = parser.parse_args(
        [
            "--disease_query_config",
            str(REPO_ROOT / "configs/rad_dino_dq_e1_native_cls.json"),
            "--dq_patch_source",
            "compressed",
            "--dq_inject_to_decoder",
            "true",
            "--dq_use_self_attn",
            "false",
            "--dq_retrieval_fusion",
            "none",
        ]
    )
    override_cfg = resolve_disease_query_config(override_args)
    assert override_cfg["patch_source"] == "compressed"
    assert override_cfg["inject_to_decoder"] is True
    assert override_cfg["use_self_attn"] is False
    assert override_cfg["retrieval_fusion"] == "none"
    print("[PASS] Config loading & CLI override precedence")


def test_disease_query_head_modes() -> None:
    torch.manual_seed(42)
    batch_size = 2
    num_compressed = 196
    num_native = 1369
    vision_width = 2048
    native_dim = 768
    retrieval_k = 21
    retrieval_dim = 512

    for rel_path, exp in CONFIG_EXPECTATIONS.items():
        cfg = resolve_disease_query_config(
            argparse.Namespace(disease_query_config=str(REPO_ROOT / rel_path))
        )
        head = DiseaseQueryHead(
            cfg,
            vision_width=vision_width,
            native_patch_dim=native_dim,
            retrieval_dim=retrieval_dim,
        )
        image_embeds = torch.randn(batch_size, num_compressed, vision_width, requires_grad=True)
        avg_embeds = torch.randn(batch_size, vision_width, requires_grad=True)
        native_patches = torch.randn(batch_size, num_native, native_dim, requires_grad=True)
        clip_memory = torch.randn(batch_size, retrieval_k, retrieval_dim, requires_grad=True)
        global_memory = (
            torch.randn(batch_size, retrieval_dim, requires_grad=True)
            if cfg["retrieval_fusion"] == "global_concat"
            else None
        )

        head.eval()
        with torch.no_grad():
            cls_eval, slots_eval = head(
                image_embeds=image_embeds,
                avg_embeds=avg_embeds,
                native_patches=native_patches,
                clip_memory=clip_memory,
                global_memory=global_memory,
            )
            assert cls_eval.shape == (batch_size, 4, 18)
            attn_eval = head.last_attn_weights
            assert attn_eval is not None
            assert attn_eval.shape == (batch_size, 18, exp["expected_patches"]), (
                f"{rel_path}: {attn_eval.shape}"
            )
            row_sums = attn_eval.sum(dim=-1)
            assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)

        head.train()
        cls_preds, disease_slots = head(
            image_embeds=image_embeds,
            avg_embeds=avg_embeds,
            native_patches=native_patches,
            clip_memory=clip_memory,
            global_memory=global_memory,
        )

        assert cls_preds.shape == (batch_size, 4, 18), f"{rel_path}: {cls_preds.shape}"
        assert not torch.isnan(cls_preds).any()

        attn = head.last_attn_weights
        assert attn is not None
        assert attn.shape == (batch_size, 18, exp["expected_patches"]), f"{rel_path}: {attn.shape}"

        if exp["inject_to_decoder"]:
            assert disease_slots is not None
            assert disease_slots.shape == (batch_size, 18, vision_width)
            loss = cls_preds.square().mean() + disease_slots.square().mean()
        else:
            assert disease_slots is None
            loss = cls_preds.square().mean()

        loss.backward()

        for name, param in head.named_parameters():
            assert param.grad is not None, f"{rel_path}: missing grad for {name}"
            assert not torch.isnan(param.grad).any(), f"{rel_path}: NaN grad for {name}"
            assert param.grad.abs().sum().item() > 0.0, f"{rel_path}: zero grad for {name}"

    # Native patch missing guard
    native_cfg = resolve_disease_query_config(
        argparse.Namespace(
            disease_query_config=str(REPO_ROOT / "configs/rad_dino_dq_e1_native_cls.json")
        )
    )
    native_head = DiseaseQueryHead(native_cfg)
    try:
        native_head(
            image_embeds=torch.randn(1, 196, 2048),
            avg_embeds=torch.randn(1, 2048),
            native_patches=None,
            global_memory=torch.randn(1, 512),
        )
        raise AssertionError("Expected ValueError when native_patches is None")
    except ValueError:
        pass

    print("[PASS] DiseaseQueryHead forward/backward/gradients across all 5 configs")


class DummyRadDinoVisualAdapter(nn.Module):
    """Lightweight CPU stub matching RadDinoVisualAdapter interface."""

    def __init__(self, visual_cfg):
        super().__init__()
        self.hidden_dim = 768
        self.output_width = int(visual_cfg.get("output_width", 2048))
        self.patch_proj = nn.Linear(self.hidden_dim, self.output_width)
        self.global_proj = nn.Linear(self.hidden_dim, self.output_width)
        self.last_native_patches = None

    def forward(self, x):
        b = x.size(0)
        native = torch.randn(b, 1369, self.hidden_dim, device=x.device)
        self.last_native_patches = native
        compressed = native[:, :196, :]
        patch_features = self.patch_proj(compressed)
        global_feature = self.global_proj(native.mean(dim=1))
        return patch_features, global_feature


def test_blip_decoder_integration() -> None:
    try:
        from transformers import BertTokenizer
        from models.med import BertConfig, BertLMHeadModel
        import models.blip as blip_mod
    except Exception as exc:
        print(f"[SKIP] BLIP_Decoder integration test skipped (transformers unavailable): {exc}")
        return

    bert_dir = REPO_ROOT / "bert-base-uncased"
    tokenizer = BertTokenizer.from_pretrained(str(bert_dir), local_files_only=True)
    tokenizer.add_special_tokens({"bos_token": "[DEC]"})
    tokenizer.add_tokens(["[BLA]", "[POS]", "[NEG]", "[UNC]"])

    labels_temp = ["[BLA]"] * 18
    prompt_temp = " ".join(labels_temp) + " "

    def fake_from_pretrained(*_args, config=None, **_kwargs):
        tiny_cfg = BertConfig(
            vocab_size=config.vocab_size,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=config.max_position_embeddings,
            encoder_width=config.encoder_width,
            add_cross_attention=True,
            is_decoder=True,
        )
        return BertLMHeadModel(tiny_cfg)

    visual_cfg = {
        "enabled": True,
        "type": "rad_dino",
        "output_width": 2048,
    }

    batch_size = 2
    images = torch.randn(batch_size, 3, 64, 64)
    captions = [
        prompt_temp + "no acute cardiopulmonary process.",
        prompt_temp + "small left pleural effusion.",
    ]
    cls_labels = torch.randint(0, 4, (batch_size, 18))
    clip_memory = torch.randn(batch_size, 21, 512)
    base_probs = np.ones(18, dtype=np.float32) * 0.5
    criterion_cls = nn.CrossEntropyLoss()

    modes = [
        ("baseline", {"enabled": False}),
        (
            "e1_native_cls",
            resolve_disease_query_config(
                argparse.Namespace(
                    disease_query_config=str(REPO_ROOT / "configs/rad_dino_dq_e1_native_cls.json")
                )
            ),
        ),
        (
            "e2_native_dec",
            resolve_disease_query_config(
                argparse.Namespace(
                    disease_query_config=str(REPO_ROOT / "configs/rad_dino_dq_e2_native_dec.json")
                )
            ),
        ),
        (
            "e4b_per_disease_ret",
            resolve_disease_query_config(
                argparse.Namespace(
                    disease_query_config=str(
                        REPO_ROOT / "configs/rad_dino_dq_e4b_per_disease_ret.json"
                    )
                )
            ),
        ),
    ]

    orig_cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        with mock.patch.object(blip_mod, "RadDinoVisualAdapter", DummyRadDinoVisualAdapter), mock.patch.object(
            blip_mod.BertLMHeadModel, "from_pretrained", side_effect=fake_from_pretrained
        ):
            for mode_name, dq_cfg in modes:
                model = blip_mod.blip_decoder(
                    args=argparse.Namespace(),
                    tokenizer=tokenizer,
                    image_size=518,
                    prompt=prompt_temp,
                    visual_cfg=visual_cfg,
                    disease_query_cfg=dq_cfg,
                )
                model.train()
                loss_lm, loss_cls = model(
                    images, captions, cls_labels, clip_memory, criterion_cls, base_probs
                )
                loss = loss_lm + 4.0 * loss_cls
                loss.backward()

                # Check DDP-critical modules receive gradients without unused parameters
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    # BERT pooler is unused in LM decoding in standard BertLMHeadModel
                    if "pooler" in name:
                        continue
                    assert param.grad is not None, f"{mode_name}: missing grad on {name}"

                if dq_cfg.get("enabled") and dq_cfg.get("retrieval_fusion") == "per_disease":
                    assert model.memory is None and model.vision_proj is None
                if dq_cfg.get("enabled"):
                    assert model.cls_head is None

                model.eval()
                with torch.no_grad():
                    if dq_cfg.get("enabled") and dq_cfg.get("inject_to_decoder"):
                        enc_embeds, _ = model._encode_and_classify(images, clip_memory)
                        assert enc_embeds.shape == (batch_size, 196 + 18, 2048)

                    gen_captions, pred_cls, pred_logits = model.generate(
                        images,
                        clip_memory,
                        num_beams=2,
                        max_length=25,
                        min_length=5,
                    )
                assert len(gen_captions) == batch_size
                assert len(pred_cls) == batch_size and len(pred_cls[0]) == 18
                assert pred_logits.shape == (batch_size, 14)
    finally:
        os.chdir(orig_cwd)

    print("[PASS] BLIP_Decoder integration (forward/backward/DDP-grads/generate) across modes")


if __name__ == "__main__":
    test_configs_and_cli_overrides()
    test_disease_query_head_modes()
    test_blip_decoder_integration()
