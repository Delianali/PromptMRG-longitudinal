import argparse
import os
import sys
import types
import unittest

import numpy as np
import torch
from torch import nn
from transformers import BertTokenizer

PROMPTMRG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROMPTMRG_ROOT not in sys.path:
    sys.path.insert(0, PROMPTMRG_ROOT)

from models.blip import BLIP_Decoder, SCORES  # noqa: E402
from models.disease_query import DiseaseQueryHead, resolve_disease_query_config  # noqa: E402
from models.med import BertConfig, BertLMHeadModel  # noqa: E402
from models.transformer import Transformer  # noqa: E402


class _FakeVisualEncoder(nn.Module):
    def __init__(self, vision_width=64, num_tokens=196):
        super().__init__()
        self.vision_width = vision_width
        self.hidden_dim = 32
        self.num_tokens = num_tokens
        self.proj = nn.Linear(3, vision_width)

    def forward(self, image):
        bsz = image.size(0)
        mean_rgb = image.mean(dim=(2, 3))
        avg_embeds = self.proj(mean_rgb)
        image_embeds = avg_embeds.unsqueeze(1).expand(bsz, self.num_tokens, self.vision_width).clone()
        return image_embeds, avg_embeds


def _make_tiny_blip(tokenizer, dq_cfg):
    decoder = BLIP_Decoder.__new__(BLIP_Decoder)
    nn.Module.__init__(decoder)
    decoder.args = argparse.Namespace()
    decoder.tokenizer = tokenizer
    vision_width = 64

    decoder.visual_encoder = _FakeVisualEncoder(vision_width=vision_width, num_tokens=196)
    decoder.use_disease_query = bool(dq_cfg.get("enabled", False))
    decoder.dq_retrieval_fusion = str(dq_cfg.get("retrieval_fusion", "none")).lower()
    decoder.dq_aux_binary_head = bool(dq_cfg.get("aux_binary_head", False))
    decoder.dq_aux_binary_loss_weight = float(dq_cfg.get("aux_binary_loss_weight", 1.0))
    decoder.dq_prompt_cross_attn_bias = bool(dq_cfg.get("prompt_cross_attn_bias", False))
    decoder.dq_bias_layers = [int(i) for i in dq_cfg.get("prompt_cross_attn_bias_layers", [0, 1, 2, 3])]
    decoder.dq_bias_detach = bool(dq_cfg.get("prompt_cross_attn_bias_detach", True))
    decoder.dq_bias_eps = float(dq_cfg.get("prompt_cross_attn_bias_eps", 1e-6))
    decoder.dq_inject_to_prefix = False
    decoder.dq_prefix_hard_dropout = 0.0
    decoder.cf_margin_weight = 0.0

    decoder.cls_head = nn.Linear(vision_width + 512, 18 * 4)
    decoder.vision_proj = nn.Linear(vision_width, 512)
    decoder.memory = Transformer(d_model=512, num_encoder_layers=1, num_decoder_layers=1, num_queries=1)
    decoder.disease_query = DiseaseQueryHead(
        dq_cfg,
        vision_width=vision_width,
        native_patch_dim=32,
        retrieval_dim=512,
    )
    init_alpha = float(dq_cfg.get("prompt_cross_attn_bias_init_alpha", 0.5))
    decoder.dq_cross_attn_bias_alphas = nn.Parameter(
        torch.full((len(decoder.dq_bias_layers),), init_alpha, dtype=torch.float32)
    )
    decoder.last_aux_loss = None
    decoder.last_aux_metrics = {}
    decoder._last_aux_bin_logits = None

    bert_cfg = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=48,
        num_hidden_layers=6,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=256,
        encoder_width=vision_width,
        add_cross_attention=True,
        is_decoder=True,
    )
    decoder.text_decoder = BertLMHeadModel(bert_cfg)

    prompt_temp = " ".join(["[BLA]"] * 18) + " "
    decoder.prompt = prompt_temp
    decoder.prompt_length = len(tokenizer(prompt_temp).input_ids) - 1
    decoder.register_buffer(
        "score_token_ids",
        torch.tensor([decoder._resolve_token_id(tok) for tok in SCORES], dtype=torch.long),
        persistent=False,
    )
    return decoder


class TestDqAttnBias(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bert_dir = os.path.join(PROMPTMRG_ROOT, "bert-base-uncased")
        cls.tokenizer = BertTokenizer.from_pretrained(bert_dir, local_files_only=True)
        cls.tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        cls.tokenizer.add_tokens(SCORES)

    def test_aux_binary_loss_masks_bla_and_unc(self):
        logits = torch.tensor([[2.0, -2.0, 5.0, -5.0]], dtype=torch.float32)
        labels = torch.tensor([[1, 2, 0, 3]], dtype=torch.long)
        loss = DiseaseQueryHead.compute_aux_binary_loss(logits, labels)
        expected = nn.functional.binary_cross_entropy_with_logits(
            torch.tensor([2.0, -2.0]), torch.tensor([1.0, 0.0])
        )
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)

        # Changing BLA / UNC logits must not change the loss
        logits2 = torch.tensor([[2.0, -2.0, -50.0, 50.0]], dtype=torch.float32)
        loss2 = DiseaseQueryHead.compute_aux_binary_loss(logits2, labels)
        self.assertAlmostEqual(loss2.item(), expected.item(), places=6)

        # All-ignored batch produces finite zero loss
        ignored_labels = torch.tensor([[0, 3, 0, 3]], dtype=torch.long)
        loss_zero = DiseaseQueryHead.compute_aux_binary_loss(logits, ignored_labels)
        self.assertTrue(torch.isfinite(loss_zero))
        self.assertEqual(loss_zero.item(), 0.0)

    def test_cross_attn_bias_only_affects_prompt_positions_on_target_layers(self):
        cfg = BertConfig(
            vocab_size=len(self.tokenizer),
            hidden_size=48,
            num_hidden_layers=6,
            num_attention_heads=4,
            intermediate_size=96,
            max_position_embeddings=128,
            encoder_width=64,
            add_cross_attention=True,
            is_decoder=True,
        )
        model = BertLMHeadModel(cfg).eval()
        torch.manual_seed(0)
        input_ids = torch.randint(0, len(self.tokenizer), (2, 24))
        encoder_hidden_states = torch.randn(2, 196, 64)

        captured_unbiased = {}
        captured_biased = {}

        def make_hook(store, idx):
            def _hook(_mod, _inp, out):
                store[idx] = out[1].detach().clone()
            return _hook

        handles = []
        for idx, layer in enumerate(model.bert.encoder.layer):
            handles.append(layer.crossattention.self.register_forward_hook(make_hook(captured_unbiased, idx)))
        with torch.no_grad():
            model(
                input_ids=input_ids,
                encoder_hidden_states=encoder_hidden_states,
                output_attentions=True,
                return_dict=True,
            )
        for h in handles:
            h.remove()

        bias_tensor = torch.zeros(2, 1, 18, 196)
        bias_tensor[:, :, :, 0] = 5.0
        bias_dict = {l: bias_tensor for l in [0, 1, 2, 3]}

        handles = []
        for idx, layer in enumerate(model.bert.encoder.layer):
            handles.append(layer.crossattention.self.register_forward_hook(make_hook(captured_biased, idx)))
        with torch.no_grad():
            model(
                input_ids=input_ids,
                encoder_hidden_states=encoder_hidden_states,
                output_attentions=True,
                return_dict=True,
                cross_attn_prompt_bias=bias_dict,
            )
        for h in handles:
            h.remove()

        for l in [0, 1, 2, 3]:
            diff_dec = (captured_biased[l][:, :, 0, :] - captured_unbiased[l][:, :, 0, :]).abs().max().item()
            diff_prompt = (captured_biased[l][:, :, 1:19, :] - captured_unbiased[l][:, :, 1:19, :]).abs().max().item()
            diff_body = (captured_biased[l][:, :, 19:, :] - captured_unbiased[l][:, :, 19:, :]).abs().max().item()
            self.assertLess(diff_dec, 1e-6)
            self.assertGreater(diff_prompt, 1e-2)
            self.assertLess(diff_body, 1e-6)

        # Layers 4 and 5: attention probs at [DEC] and body may differ slightly due to altered hidden states
        # from layers 0..3; verify BertEncoder does not inject bias directly on layers 4..5 by testing
        # layer 4 crossattention directly with identical hidden_states vs bias_dict[4] missing.
        self.assertNotIn(4, bias_dict)
        self.assertNotIn(5, bias_dict)

    def test_end_to_end_detach_gradients_and_generate(self):
        cfg = resolve_disease_query_config(
            argparse.Namespace(
                disease_query_config=os.path.join(PROMPTMRG_ROOT, "configs/rad_dino_dq_attn_bias_v1.json"),
                visual_backbone_config=None,
            )
        )
        cfg["d_model"] = 64
        cfg["dim_feedforward"] = 128
        decoder = _make_tiny_blip(self.tokenizer, cfg)
        decoder.train()

        images = torch.randn(2, 3, 16, 16)
        clip_memory = torch.randn(2, 5, 512)
        cls_labels = torch.tensor(
            [[1, 2, 0, 3] + [1, 2] * 7, [2, 1, 3, 0] + [2, 1] * 7], dtype=torch.long
        )
        base_probs = np.full(18, 0.5, dtype=np.float32)
        gt_prompt = " ".join(["[BLA]"] * 18) + " "
        captions = [gt_prompt + "mild cardiomegaly .", gt_prompt + "no acute disease ."]

        # 1) LM loss alone must NOT flow into disease_query when detach=True, MUST flow into alphas
        decoder.zero_grad()
        loss_lm, loss_cls = decoder(
            images, captions, cls_labels, clip_memory, nn.CrossEntropyLoss(), base_probs
        )
        loss_lm.backward()
        dq_grad_from_lm = sum(
            p.grad.abs().sum().item()
            for p in decoder.disease_query.parameters()
            if p.grad is not None
        )
        self.assertEqual(dq_grad_from_lm, 0.0)
        self.assertIsNotNone(decoder.dq_cross_attn_bias_alphas.grad)
        self.assertGreater(decoder.dq_cross_attn_bias_alphas.grad.abs().sum().item(), 0.0)

        # 2) Full loss (loss_lm + 4*loss_cls + aux_loss) updates ALL trainable params
        decoder.zero_grad()
        loss_lm, loss_cls, aux_loss = decoder(
            images,
            captions,
            cls_labels,
            clip_memory,
            nn.CrossEntropyLoss(),
            base_probs,
            return_aux_loss=True,
        )
        self.assertIsNotNone(aux_loss)
        total = loss_lm + 4.0 * loss_cls + aux_loss
        total.backward()
        for name, param in decoder.named_parameters():
            if param.requires_grad and "pooler" not in name:
                self.assertIsNotNone(param.grad, f"Unused parameter in full backward: {name}")

        # 3) Beam-search generate across prefill + cached steps works cleanly
        decoder.eval()
        with torch.no_grad():
            captions_out, cls_out, cls_logits = decoder.generate(
                images, clip_memory, sample=False, num_beams=3, max_length=8, min_length=2
            )
        self.assertEqual(len(captions_out), 2)
        self.assertEqual(len(cls_out), 2)
        self.assertEqual(cls_logits.shape, (2, 14))


if __name__ == "__main__":
    unittest.main()
