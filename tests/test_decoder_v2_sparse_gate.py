import os
import sys
import unittest

import torch

PROMPTMRG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROMPTMRG_ROOT not in sys.path:
    sys.path.insert(0, PROMPTMRG_ROOT)

from models.med import BertConfig, BertLayer, BertSelfAttention, entmax15  # noqa: E402


class TestDecoderV2SparseGate(unittest.TestCase):
    def _make_config(
        self,
        sparse_type="softmax",
        learnable_temp=False,
        gate_type="none",
        gate_scale=2.0,
        v2_layers=None,
    ):
        cfg = BertConfig(
            vocab_size=30522,
            hidden_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=96,
            add_cross_attention=True,
            is_decoder=True,
            attention_probs_dropout_prob=0.0,
            hidden_dropout_prob=0.0,
        )
        cfg.encoder_width = 64
        cfg.cross_attn_sparse_type = sparse_type
        cfg.cross_attn_learnable_temp = learnable_temp
        cfg.cross_attn_gate_type = gate_type
        cfg.cross_attn_gate_scale = gate_scale
        cfg.cross_attn_v2_layers = v2_layers
        return cfg

    def test_entmax15_properties_and_gradcheck(self):
        torch.manual_seed(42)
        logits = torch.tensor([[3.0, 2.5, -2.0, -5.0, -10000.0]], dtype=torch.float64)
        probs = entmax15(logits, dim=-1)
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(1, dtype=torch.float64), atol=1e-6))
        self.assertEqual(probs[0, -1].item(), 0.0)
        self.assertTrue((probs[0, -2:] == 0.0).all().item())

        grad_in = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda t: entmax15(t, dim=-1), (grad_in,), eps=1e-6, atol=1e-4))

    def test_v2_init_gate_and_gradients(self):
        torch.manual_seed(0)
        cfg = self._make_config(
            sparse_type="entmax15",
            learnable_temp=True,
            gate_type="head",
            gate_scale=2.0,
            v2_layers=None,
        )
        attn = BertSelfAttention(cfg, is_cross_attention=True, layer_num=0)
        attn.save_attention = True

        hidden = torch.randn(2, 5, cfg.hidden_size, requires_grad=True)
        enc = torch.randn(2, 16, cfg.encoder_width, requires_grad=True)
        out = attn(hidden, encoder_hidden_states=enc, output_attentions=True)
        context, probs = out[0], out[1]

        self.assertIsNotNone(attn.last_gate_values)
        self.assertEqual(tuple(attn.last_gate_values.shape), (2, 5, cfg.num_attention_heads))
        self.assertTrue(torch.allclose(attn.last_gate_values, torch.ones_like(attn.last_gate_values)))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(2, cfg.num_attention_heads, 5)))
        self.assertTrue((probs == 0.0).any().item())

        loss = (context ** 2).sum()
        loss.backward()

        for param_name in ("cross_attn_log_temp",):
            p = getattr(attn, param_name)
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())
            self.assertGreater(p.grad.abs().sum().item(), 0.0)

        self.assertIsNotNone(attn.cross_attn_gate.weight.grad)
        self.assertIsNotNone(attn.cross_attn_gate.bias.grad)
        self.assertTrue(torch.isfinite(attn.cross_attn_gate.weight.grad).all().item())
        self.assertTrue(torch.isfinite(attn.cross_attn_gate.bias.grad).all().item())
        self.assertGreater(attn.cross_attn_gate.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(attn.cross_attn_gate.bias.grad.abs().sum().item(), 0.0)

    def test_disabled_matches_baseline_and_layer_filter(self):
        torch.manual_seed(7)
        cfg_default = self._make_config()
        attn_default = BertSelfAttention(cfg_default, is_cross_attention=True, layer_num=0)
        param_names = [n for n, _ in attn_default.named_parameters()]
        self.assertNotIn("cross_attn_log_temp", param_names)
        self.assertFalse(any("cross_attn_gate" in n for n in param_names))

        cfg_filtered = self._make_config(
            sparse_type="entmax15",
            learnable_temp=True,
            gate_type="head",
            v2_layers=[1],
        )
        layer0 = BertLayer(cfg_filtered, layer_num=0)
        layer1 = BertLayer(cfg_filtered, layer_num=1)
        self.assertEqual(layer0.crossattention.self.cross_attn_sparse_type, "softmax")
        self.assertEqual(layer0.crossattention.self.cross_attn_gate_type, "none")
        self.assertFalse(layer0.crossattention.self.cross_attn_learnable_temp)
        self.assertEqual(layer1.crossattention.self.cross_attn_sparse_type, "entmax15")
        self.assertEqual(layer1.crossattention.self.cross_attn_gate_type, "head")
        self.assertTrue(layer1.crossattention.self.cross_attn_learnable_temp)

    def test_trainer_param_group_classification(self):
        cfg = self._make_config(
            sparse_type="entmax15",
            learnable_temp=True,
            gate_type="head",
        )
        layer = BertLayer(cfg, layer_num=0)
        cross_wd, cross_non_wd = [], []
        for n, p in layer.named_parameters():
            if not p.requires_grad:
                continue
            is_non_wd = p.ndim < 2 or "bias" in n or "ln" in n or "bn" in n
            if "crossattention" in n:
                (cross_non_wd if is_non_wd else cross_wd).append(n)
        self.assertIn("crossattention.self.cross_attn_gate.weight", cross_wd)
        self.assertIn("crossattention.self.cross_attn_gate.bias", cross_non_wd)
        self.assertIn("crossattention.self.cross_attn_log_temp", cross_non_wd)


if __name__ == "__main__":
    unittest.main()
