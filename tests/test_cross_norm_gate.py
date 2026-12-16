import argparse
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

PROMPTMRG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROMPTMRG_ROOT not in sys.path:
    sys.path.insert(0, PROMPTMRG_ROOT)

from models.med import BertConfig, BertLMHeadModel  # noqa: E402
from modules.trainer import BaseTrainer  # noqa: E402


class _DummyTrainer(BaseTrainer):
    def _train_epoch(self, epoch):
        return {}


def _make_bert_config(**overrides) -> BertConfig:
    cfg = BertConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=12,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        encoder_width=32,
        add_cross_attention=True,
        is_decoder=True,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class CrossNormGateTests(unittest.TestCase):
    def test_disabled_matches_original_and_has_no_gate_params(self) -> None:
        torch.manual_seed(0)
        cfg_default = _make_bert_config()
        m_default = BertLMHeadModel(cfg_default).eval()

        torch.manual_seed(0)
        cfg_off = _make_bert_config(cross_norm_gate=False)
        m_off = BertLMHeadModel(cfg_off).eval()

        for n, _ in m_off.named_parameters():
            self.assertNotIn("cross_norm_gate", n)

        input_ids = torch.randint(0, 128, (2, 10))
        enc = torch.randn(2, 8, 32)
        with torch.no_grad():
            out1 = m_default(input_ids=input_ids, encoder_hidden_states=enc, mode="multimodal").logits
            out2 = m_off(input_ids=input_ids, encoder_hidden_states=enc, mode="multimodal").logits
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6))

    def test_enabled_all_layers_init_grad_and_affine_false(self) -> None:
        torch.manual_seed(42)
        cfg = _make_bert_config(
            cross_norm_gate=True,
            cross_norm_gate_min=0.05,
            cross_norm_gate_max=0.50,
            cross_norm_gate_init=0.10,
            cross_norm_gate_layers=None,
        )
        model = BertLMHeadModel(cfg).train()

        gate_logits = []
        for idx, layer in enumerate(model.bert.encoder.layer):
            self.assertFalse(layer.attention.output.use_cross_norm_gate)
            ca_out = layer.crossattention.output
            self.assertTrue(ca_out.use_cross_norm_gate, f"Layer {idx} missing gate")
            self.assertFalse(ca_out.cross_norm_gate_ln.elementwise_affine)
            self.assertAlmostEqual(float(ca_out.get_cross_norm_gate_value().item()), 0.10, places=6)
            gate_logits.append(ca_out.cross_norm_gate_logit)

        self.assertEqual(len(gate_logits), 12)

        input_ids = torch.randint(0, 128, (2, 12))
        labels = input_ids.clone()
        enc = torch.randn(2, 8, 32)
        out = model(input_ids=input_ids, labels=labels, encoder_hidden_states=enc, mode="multimodal")
        out.loss.backward()

        for idx, logit in enumerate(gate_logits):
            self.assertIsNotNone(logit.grad, f"Layer {idx} gate grad is None")
            self.assertGreater(float(logit.grad.abs().item()), 0.0, f"Layer {idx} gate grad is 0")

    def test_optimizer_grouping_separates_gate_and_cross_attn(self) -> None:
        cfg = _make_bert_config(
            cross_norm_gate=True,
            cross_norm_gate_min=0.05,
            cross_norm_gate_max=0.50,
            cross_norm_gate_init=0.10,
            cross_norm_gate_layers=None,
        )

        class _Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.text_decoder = BertLMHeadModel(cfg)

        wrapper = _Wrapper()
        with tempfile.TemporaryDirectory() as tmpdir:
            args = argparse.Namespace(
                batch_size=2,
                init_lr=5e-5,
                min_lr=5e-6,
                warmup_lr=5e-7,
                weight_decay=0.05,
                epochs=6,
                monitor_metric="ce_f1",
                save_dir=tmpdir,
                cross_attn_lr_mult=5.0,
                cross_attn_min_lr=None,
                cross_norm_gate=True,
                cross_norm_gate_lr_mult=10.0,
            )
            with patch("modules.trainer.CheXbertMetrics", return_value=None):
                trainer = _DummyTrainer(
                    wrapper,
                    nn.CrossEntropyLoss(),
                    np.ones(18),
                    lambda *_: {},
                    args,
                    torch.device("cpu"),
                    True,
                )

        groups = {g["group_name"]: g for g in trainer.optimizer.param_groups}
        self.assertIn("cross_norm_gate", groups)
        self.assertIn("cross_attn_wd", groups)
        self.assertIn("cross_attn_non_wd", groups)

        gate_g = groups["cross_norm_gate"]
        self.assertEqual(sum(p.numel() for p in gate_g["params"]), 12)
        self.assertEqual(gate_g["weight_decay"], 0.0)
        self.assertAlmostEqual(gate_g["init_lr"], 5e-5 * 10.0, places=10)

        ca_wd_g = groups["cross_attn_wd"]
        self.assertAlmostEqual(ca_wd_g["init_lr"], 5e-5 * 5.0, places=10)
        self.assertEqual(ca_wd_g["weight_decay"], 0.05)


if __name__ == "__main__":
    unittest.main()
