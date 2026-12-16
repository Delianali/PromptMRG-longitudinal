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


class _CaptureDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_input_ids = None
        self.last_attention_mask = None
        self.last_labels = None
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        encoder_hidden_states=None,
        labels=None,
        return_dict=True,
    ):
        self.last_input_ids = input_ids.detach().clone()
        self.last_attention_mask = attention_mask.detach().clone()
        self.last_labels = labels.detach().clone()
        loss = (encoder_hidden_states.sum() * 0.0) + self.bias.sum()
        return types.SimpleNamespace(loss=loss)


class TestPredPromptForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bert_dir = os.path.join(PROMPTMRG_ROOT, "bert-base-uncased")
        cls.tokenizer = BertTokenizer.from_pretrained(bert_dir, local_files_only=True)
        cls.tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        cls.tokenizer.add_tokens(SCORES)
        cls.score_ids = [cls.tokenizer.encode(tok, add_special_tokens=False)[0] for tok in SCORES]
        assert len(set(cls.score_ids)) == len(SCORES)
        assert cls.tokenizer.unk_token_id not in cls.score_ids

    def _build_stub_decoder(self, raw_cls_logits):
        decoder = BLIP_Decoder.__new__(BLIP_Decoder)
        nn.Module.__init__(decoder)
        decoder.tokenizer = self.tokenizer
        decoder.use_disease_query = False
        decoder.dq_inject_to_prefix = False
        decoder.dq_prefix_hard_dropout = 0.0
        decoder.cf_margin_weight = 0.0
        decoder.disease_query = None
        prompt_temp = " ".join(["[BLA]"] * 18) + " "
        decoder.prompt = prompt_temp
        decoder.prompt_length = len(self.tokenizer(prompt_temp).input_ids) - 1
        decoder.register_buffer(
            "score_token_ids",
            torch.tensor([decoder._resolve_token_id(tok) for tok in SCORES], dtype=torch.long),
            persistent=False,
        )
        decoder.text_decoder = _CaptureDecoder()

        cls_param = nn.Parameter(raw_cls_logits.clone())
        decoder.cls_param = cls_param

        def fake_encode_and_classify(image, clip_memory):
            image_embeds = torch.ones(image.size(0), 4, 16, device=image.device, dtype=torch.float32)
            return image_embeds, decoder.cls_param + 0.0

        decoder._encode_and_classify = fake_encode_and_classify
        return decoder

    def test_gt_vs_raw_pred_prompt_and_targets(self):
        # Batch of 2 samples, 18 slots
        raw_logits = torch.zeros(2, 4, 18, dtype=torch.float32)
        # Raw argmax for sample 0 -> all class 2 ([NEG]), sample 1 -> alternating class 1 ([POS]) / 3 ([UNC])
        raw_logits[0, 2, :] = 3.0
        raw_logits[0, 1, :] = 2.0  # Would flip to class 1 if huge base_probs log adjustment were applied first!
        for j in range(18):
            raw_logits[1, 1 if j % 2 == 0 else 3, j] = 4.0

        decoder = self._build_stub_decoder(raw_logits)
        criterion_cls = nn.CrossEntropyLoss()

        # Extreme base_probs so log(base_probs) boosts class 1 by +10 after raw argmax
        base_probs = np.full(18, np.exp(10.0), dtype=np.float32)
        images = torch.zeros(2, 3, 8, 8)
        clip_memory = torch.zeros(2, 2, 16)
        cls_labels = torch.zeros(2, 18, dtype=torch.long)

        gt_prompt = " ".join(["[BLA]"] * 18) + " "
        captions = [
            gt_prompt + "no acute cardiopulmonary process .",
            gt_prompt + "mild cardiomegaly and small effusion .",
        ]

        # 1) use_pred_prompt=False -> keeps GT prompt tokens ([BLA])
        loss_lm_gt, loss_cls_gt = decoder(
            images, captions, cls_labels, clip_memory, criterion_cls, base_probs, use_pred_prompt=False
        )
        self.assertEqual(decoder.prompt_length, 19)
        self.assertTrue(torch.all(decoder.text_decoder.last_input_ids[:, 0] == self.tokenizer.bos_token_id))
        self.assertTrue(torch.all(decoder.text_decoder.last_input_ids[:, 1:19] == self.score_ids[0]))
        self.assertTrue(torch.all(decoder.text_decoder.last_labels[:, :19] == -100))
        self.assertTrue(torch.any(decoder.text_decoder.last_labels[:, 19:] != -100))

        # 2) use_pred_prompt=True -> uses raw argmax BEFORE logit adjustment
        loss_lm_pred, loss_cls_pred = decoder(
            images, captions, cls_labels, clip_memory, criterion_cls, base_probs, use_pred_prompt=True
        )
        expected_0 = torch.full((18,), self.score_ids[2], dtype=torch.long)
        expected_1 = torch.tensor(
            [self.score_ids[1 if j % 2 == 0 else 3] for j in range(18)], dtype=torch.long
        )
        self.assertTrue(torch.equal(decoder.text_decoder.last_input_ids[0, 1:19], expected_0))
        self.assertTrue(torch.equal(decoder.text_decoder.last_input_ids[1, 1:19], expected_1))
        self.assertTrue(torch.all(decoder.text_decoder.last_labels[:, :19] == -100))

        # Verify loss_cls matches logit-adjusted computation and backward succeeds
        expected_adj = raw_logits.clone()
        expected_adj[:, 1, :] += torch.log(torch.from_numpy(base_probs)).view(1, -1)
        expected_loss_cls = criterion_cls(expected_adj, cls_labels)
        self.assertAlmostEqual(loss_cls_pred.item(), expected_loss_cls.item(), places=5)
        self.assertAlmostEqual(loss_cls_gt.item(), expected_loss_cls.item(), places=5)

        total_loss = loss_lm_pred + 4.0 * loss_cls_pred
        total_loss.backward()
        self.assertIsNotNone(decoder.cls_param.grad)
        self.assertGreater(decoder.cls_param.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
