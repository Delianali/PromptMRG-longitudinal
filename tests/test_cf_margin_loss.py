import argparse
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import BertTokenizer

PROMPTMRG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROMPTMRG_ROOT not in sys.path:
    sys.path.insert(0, PROMPTMRG_ROOT)

from models.blip import BLIP_Decoder, SCORES  # noqa: E402
from models.med import BertConfig, BertLMHeadModel  # noqa: E402


class _DummyVisualEncoder(nn.Module):
    def __init__(self, width: int = 64, n_tokens: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(3, width)
        self.n_tokens = n_tokens

    def forward(self, image: torch.Tensor):
        b = image.size(0)
        mean_rgb = image.mean(dim=(2, 3))
        base = self.proj(mean_rgb)
        tokens = base.unsqueeze(1).repeat(1, self.n_tokens, 1)
        return tokens, base


class _DummyMemory(nn.Module):
    def forward(self, memory, _mask1, query, _mask2):
        return query


def _build_tiny_decoder(tokenizer, **arg_overrides) -> BLIP_Decoder:
    defaults = dict(
        image_size=32,
        clip_k=2,
        retrieval_source="clip",
        clip_features_path=None,
        cf_margin_weight=0.0,
        cf_margin=0.5,
        cf_token_scope="laterality_disease",
    )
    defaults.update(arg_overrides)
    args = argparse.Namespace(**defaults)

    tiny_cfg = BertConfig(
        vocab_size=30522,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
        encoder_width=64,
        add_cross_attention=True,
        is_decoder=True,
    )

    def _fake_from_pretrained(_name, config=None):
        return BertLMHeadModel(tiny_cfg)

    with (
        patch("models.blip.blip_resnet", return_value=_DummyVisualEncoder(width=2048, n_tokens=8)),
        patch("models.blip.BertConfig.from_json_file", return_value=tiny_cfg),
        patch("models.blip.BertLMHeadModel.from_pretrained", side_effect=_fake_from_pretrained),
        patch("models.blip.Transformer", return_value=_DummyMemory()),
    ):
        prompt_temp = " ".join(["[BLA]"] * 18) + " "
        model = BLIP_Decoder(args, tokenizer, image_size=32, prompt=prompt_temp)
    return model


class CounterfactualMarginLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = BertTokenizer.from_pretrained(os.path.join(PROMPTMRG_ROOT, "bert-base-uncased"))
        cls.tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        cls.tokenizer.add_tokens(SCORES)

    def _make_inputs(self):
        torch.manual_seed(7)
        images = torch.randn(2, 3, 32, 32)
        captions = [
            " ".join(["[BLA]"] * 18) + " there is a left pleural effusion .",
            " ".join(["[BLA]"] * 18) + " right pulmonary edema without pneumothorax .",
        ]
        cls_labels = torch.zeros(2, 18, dtype=torch.long)
        clip_memory = torch.randn(2, 2, 512)
        base_probs = np.ones(18, dtype=np.float32)
        return images, captions, cls_labels, clip_memory, base_probs

    def test_disabled_returns_none_aux_and_no_cf_state_dict_keys(self) -> None:
        model = _build_tiny_decoder(self.tokenizer, cf_margin_weight=0.0).train()
        images, captions, cls_labels, clip_memory, base_probs = self._make_inputs()
        loss_lm, loss_cls, aux_loss = model(
            images,
            captions,
            cls_labels,
            clip_memory,
            nn.CrossEntropyLoss(),
            base_probs,
            return_aux_loss=True,
        )
        self.assertIsNone(aux_loss)
        self.assertGreater(float(loss_lm.item()), 0.0)
        self.assertGreater(float(loss_cls.item()), 0.0)
        for k in model.state_dict().keys():
            self.assertFalse(k.startswith("cf_"), f"Unexpected persistent key: {k}")

    def test_enabled_computes_aux_loss_grads_and_nonpersistent_buffers(self) -> None:
        model = _build_tiny_decoder(self.tokenizer, cf_margin_weight=0.5, cf_margin=0.5).train()
        images, captions, cls_labels, clip_memory, base_probs = self._make_inputs()
        loss_lm, loss_cls, aux_loss = model(
            images,
            captions,
            cls_labels,
            clip_memory,
            nn.CrossEntropyLoss(),
            base_probs,
            return_aux_loss=True,
        )
        self.assertIsNotNone(aux_loss)
        self.assertGreater(float(aux_loss.item()), 0.0)
        self.assertIn("loss_cf", model.last_aux_metrics)
        self.assertIn("cf_gap", model.last_aux_metrics)
        self.assertIn("cf_lat_gap", model.last_aux_metrics)

        (loss_lm + 4.0 * loss_cls + aux_loss).backward()
        ca_grad_norms = [
            float(p.grad.abs().sum().item())
            for n, p in model.text_decoder.named_parameters()
            if "crossattention" in n and p.grad is not None
        ]
        self.assertGreater(len(ca_grad_norms), 0)
        self.assertGreater(sum(ca_grad_norms), 0.0)

        for k in model.state_dict().keys():
            self.assertFalse(k.startswith("cf_"), f"Unexpected persistent key: {k}")

    def test_hinge_saturation(self) -> None:
        margin = 0.5
        nll_real = torch.tensor([1.0, 0.8])
        nll_fake_saturated = torch.tensor([1.6, 1.5])
        nll_fake_active = torch.tensor([1.1, 0.9])
        self.assertAlmostEqual(
            float(F.relu(margin - (nll_fake_saturated - nll_real)).mean().item()),
            0.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(F.relu(margin - (nll_fake_active - nll_real)).mean().item()),
            0.4,
            places=6,
        )

    def test_token_mask_contents(self) -> None:
        model = _build_tiny_decoder(
            self.tokenizer,
            cf_margin_weight=0.5,
            cf_token_scope="laterality_disease",
        )
        for word in ("left", "right", "bilateral", "effusion", "edema"):
            ids = self.tokenizer.encode(word, add_special_tokens=False)
            self.assertTrue(
                any(bool(model.cf_target_token_mask[tid].item()) for tid in ids),
                f"Expected target token mask True for {word}",
            )
        for non_target in (".", "the", "no"):
            ids = self.tokenizer.encode(non_target, add_special_tokens=False)
            self.assertTrue(
                all(not bool(model.cf_target_token_mask[tid].item()) for tid in ids),
                f"Expected target token mask False for {non_target}",
            )
        self.assertFalse(bool(model.cf_target_token_mask[self.tokenizer.pad_token_id].item()))


if __name__ == "__main__":
    unittest.main()
