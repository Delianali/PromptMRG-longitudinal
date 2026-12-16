import os
import warnings
warnings.filterwarnings("ignore")

from models.med import BertConfig, BertModel, BertLMHeadModel
from transformers import BertTokenizer
from models.resnet import blip_resnet
from models.rad_dino_visual import RadDinoVisualAdapter
from models.disease_query import DiseaseQueryHead

import torch
from torch import nn
import torch.nn.functional as F

from models.transformer import Transformer

CONDITIONS = [
    'enlarged cardiomediastinum',
    'cardiomegaly',
    'lung opacity',
    'lung lesion',
    'edema',
    'consolidation',
    'pneumonia',
    'atelectasis',
    'pneumothorax',
    'pleural effusion',
    'pleural other',
    'fracture',
    'support devices',
    'no finding',
]

SCORES = [
'[BLA]',
'[POS]',
'[NEG]',
'[UNC]'
]

CF_DISEASE_WORDS = [
    "effusion", "effusions", "cardiomegaly", "enlarged", "edema", "atelectasis",
    "pneumothorax", "consolidation", "opacity", "opacities", "opacification",
    "pneumonia", "fracture", "fractures", "infiltrate", "infiltrates",
    "congestion", "pleural", "pulmonary", "cardiomediastinal", "lesion",
    "nodule", "mass", "catheter", "picc", "tube", "wires", "pacemaker", "device", "devices",
]

CF_LATERALITY_WORDS = [
    "left", "right", "bilateral", "bilaterally", "upper", "middle", "lower",
    "lobe", "lobes", "base", "bases", "basilar", "apical", "apex",
    "retrocardiac", "perihilar", "hilar", "hemithorax", "lung", "lungs", "side", "sided",
]

CF_GENERIC_SUFFIX_SUBWORDS = frozenset({"##s", "##es", "##ed", "##ing", "##ly", "##er", "##al"})

class BLIP_Decoder(nn.Module):
    def __init__(self,                 
                 args,
                 tokenizer=None,
                 image_size = 224,
                 prompt = '',
                 visual_cfg = None,
                 disease_query_cfg = None,
                 ):
        super().__init__()
        self.args = args
        
        if visual_cfg and visual_cfg.get("enabled", False) and str(visual_cfg.get("type", "")).lower() == "rad_dino":
            vision_width = int(visual_cfg.get("output_width", 2048))
            self.visual_encoder = RadDinoVisualAdapter(visual_cfg)
        else:
            vision_width = 2048
            self.visual_encoder = blip_resnet(args)

        self.use_disease_query = bool(disease_query_cfg and disease_query_cfg.get("enabled", False))
        self.dq_retrieval_fusion = (
            str(disease_query_cfg.get("retrieval_fusion", "global_concat")).lower()
            if self.use_disease_query
            else "global_concat"
        )
        self.dq_aux_binary_head = (
            bool(disease_query_cfg.get("aux_binary_head", False))
            if self.use_disease_query
            else False
        )
        self.dq_aux_binary_loss_weight = (
            float(disease_query_cfg.get("aux_binary_loss_weight", 1.0))
            if self.dq_aux_binary_head
            else 0.0
        )
        self.dq_prompt_cross_attn_bias = (
            bool(disease_query_cfg.get("prompt_cross_attn_bias", False))
            if self.use_disease_query
            else False
        )
        self.dq_bias_layers = (
            [int(i) for i in disease_query_cfg.get("prompt_cross_attn_bias_layers", [0, 1, 2, 3])]
            if self.dq_prompt_cross_attn_bias
            else []
        )
        self.dq_bias_detach = (
            bool(disease_query_cfg.get("prompt_cross_attn_bias_detach", True))
            if self.dq_prompt_cross_attn_bias
            else True
        )
        self.dq_bias_eps = (
            float(disease_query_cfg.get("prompt_cross_attn_bias_eps", 1e-6))
            if self.dq_prompt_cross_attn_bias
            else 1e-6
        )

        if not self.use_disease_query or self.dq_aux_binary_head:
            self.cls_head = nn.Linear(vision_width+512, 18*4)
            nn.init.normal_(self.cls_head.weight, std=0.001)
            if self.cls_head.bias is not None:
                nn.init.constant_(self.cls_head.bias, 0)
        else:
            self.cls_head = None

        if not self.use_disease_query or self.dq_aux_binary_head or self.dq_retrieval_fusion == "global_concat":
            self.vision_proj = nn.Linear(vision_width, 512)
            self.memory = Transformer(d_model=512,
                                      num_encoder_layers=2,
                                      num_decoder_layers=2,
                                      num_queries=1)
        else:
            self.vision_proj = None
            self.memory = None

        if self.use_disease_query:
            native_patch_dim = int(getattr(self.visual_encoder, "hidden_dim", vision_width))
            self.disease_query = DiseaseQueryHead(
                disease_query_cfg,
                vision_width=vision_width,
                native_patch_dim=native_patch_dim,
                retrieval_dim=512,
            )
            self.dq_inject_to_prefix = bool(disease_query_cfg.get("inject_to_prefix", False))
            self.dq_prefix_hard_dropout = (
                float(disease_query_cfg.get("prefix_hard_dropout", 0.0))
                if self.dq_inject_to_prefix
                else 0.0
            )
        else:
            self.disease_query = None
            self.dq_inject_to_prefix = False
            self.dq_prefix_hard_dropout = 0.0

        if self.dq_prompt_cross_attn_bias and self.dq_bias_layers:
            init_alpha = float(disease_query_cfg.get("prompt_cross_attn_bias_init_alpha", 0.5))
            self.dq_cross_attn_bias_alphas = nn.Parameter(
                torch.full((len(self.dq_bias_layers),), init_alpha, dtype=torch.float32)
            )
        else:
            self.dq_cross_attn_bias_alphas = None

        self.last_aux_loss = None
        self.last_aux_metrics = {}
        self._last_aux_bin_logits = None

        self.tokenizer = tokenizer   
        
        decoder_config = BertConfig.from_json_file('configs/bert_config.json')
        decoder_config.encoder_width = vision_width
        decoder_config.add_cross_attention = True
        decoder_config.is_decoder = True
        decoder_config.cross_attn_sparse_type = getattr(args, "cross_attn_sparse_type", "softmax")
        decoder_config.cross_attn_learnable_temp = bool(getattr(args, "cross_attn_learnable_temp", False))
        decoder_config.cross_attn_gate_type = getattr(args, "cross_attn_gate_type", "none")
        decoder_config.cross_attn_gate_scale = float(getattr(args, "cross_attn_gate_scale", 2.0))
        v2_layers_raw = getattr(args, "cross_attn_v2_layers", "all")
        if v2_layers_raw is None or str(v2_layers_raw).strip().lower() in ("", "all"):
            decoder_config.cross_attn_v2_layers = None
        else:
            decoder_config.cross_attn_v2_layers = [
                int(x.strip()) for x in str(v2_layers_raw).split(",") if x.strip()
            ]
        decoder_config.cross_norm_gate = bool(getattr(args, "cross_norm_gate", False))
        decoder_config.cross_norm_gate_min = float(getattr(args, "cross_norm_gate_min", 0.05))
        decoder_config.cross_norm_gate_max = float(getattr(args, "cross_norm_gate_max", 0.50))
        decoder_config.cross_norm_gate_init = float(getattr(args, "cross_norm_gate_init", 0.10))
        norm_gate_layers_raw = getattr(args, "cross_norm_gate_layers", "all")
        if norm_gate_layers_raw is None or str(norm_gate_layers_raw).strip().lower() in ("", "all"):
            decoder_config.cross_norm_gate_layers = None
        else:
            decoder_config.cross_norm_gate_layers = [
                int(x.strip()) for x in str(norm_gate_layers_raw).split(",") if x.strip()
            ]
        self.text_decoder = BertLMHeadModel.from_pretrained('bert-base-uncased',config=decoder_config)
        
        self.text_decoder.resize_token_embeddings(len(self.tokenizer))
        
        self.prompt = prompt
        self.prompt_length = len(self.tokenizer(self.prompt).input_ids)-1
        self.cf_margin_weight = float(getattr(args, "cf_margin_weight", 0.0))
        self.cf_margin = float(getattr(args, "cf_margin", 0.5))
        self.cf_token_scope = str(getattr(args, "cf_token_scope", "laterality_disease"))
        if self.cf_token_scope not in ("laterality", "laterality_disease", "all_body"):
            raise ValueError(f"Unsupported cf_token_scope: {self.cf_token_scope!r}")
        if self.tokenizer is not None:
            score_token_ids = [self._resolve_token_id(tok) for tok in SCORES]
            self.register_buffer(
                "score_token_ids",
                torch.tensor(score_token_ids, dtype=torch.long),
                persistent=False,
            )
            lat_mask = self._build_cf_word_mask(CF_LATERALITY_WORDS)
            self.register_buffer("cf_lat_token_mask", lat_mask, persistent=False)
            if self.cf_token_scope == "laterality":
                target_mask = lat_mask.clone()
            elif self.cf_token_scope == "laterality_disease":
                target_mask = lat_mask | self._build_cf_word_mask(CF_DISEASE_WORDS)
            else:
                target_mask = torch.ones(len(self.tokenizer), dtype=torch.bool)
            self.register_buffer("cf_target_token_mask", target_mask, persistent=False)

    def _build_cf_word_mask(self, words):
        vocab_size = len(self.tokenizer)
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        for word in words:
            ids = self.tokenizer.encode(word, add_special_tokens=False)
            tokens = self.tokenizer.convert_ids_to_tokens(ids)
            for tid, tok in zip(ids, tokens):
                if 0 <= tid < vocab_size and tok not in CF_GENERIC_SUFFIX_SUBWORDS:
                    mask[tid] = True
            direct_id = self.tokenizer.convert_tokens_to_ids(word)
            if (
                direct_id is not None
                and 0 <= direct_id < vocab_size
                and (unk_id is None or direct_id != unk_id)
                and word not in CF_GENERIC_SUFFIX_SUBWORDS
            ):
                mask[direct_id] = True
        return mask

    def _resolve_token_id(self, token):
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        for candidate in (token, token.lower()):
            tok_id = self.tokenizer.convert_tokens_to_ids(candidate)
            if tok_id is not None and tok_id >= 0 and (unk_id is None or tok_id != unk_id):
                return int(tok_id)
        ids = self.tokenizer.encode(token, add_special_tokens=False)
        if len(ids) == 1 and ids[0] >= 0 and (unk_id is None or ids[0] != unk_id):
            return int(ids[0])
        raise ValueError(f"Failed to resolve valid token ID for {token!r} (got {ids})")

    def _build_cross_attn_prompt_bias(self, num_beams=1):
        if not getattr(self, "dq_prompt_cross_attn_bias", False):
            return None
        disease_query = getattr(self, "disease_query", None)
        bias_layers = getattr(self, "dq_bias_layers", None)
        alphas = getattr(self, "dq_cross_attn_bias_alphas", None)
        if disease_query is None or not bias_layers or alphas is None:
            return None
        attn_weights = getattr(disease_query, "last_attn_weights", None)
        if attn_weights is None:
            return None
        if getattr(self, "dq_bias_detach", True):
            attn_weights = attn_weights.detach()
        eps = float(getattr(self, "dq_bias_eps", 1e-6))
        log_prior = torch.log(attn_weights.clamp_min(0.0) + eps)
        if num_beams > 1:
            log_prior = log_prior.repeat_interleave(num_beams, dim=0)
        return {
            layer_idx: (torch.clamp(alphas[idx], min=0.0) * log_prior).unsqueeze(1)
            for idx, layer_idx in enumerate(bias_layers)
        }

    def _encode_and_classify(self, image, clip_memory):
        image_embeds, avg_embeds = self.visual_encoder(image)
        self._last_aux_bin_logits = None

        if not self.use_disease_query or getattr(self, "dq_aux_binary_head", False):
            # NxKxC -> KxNxC
            clip_memory_perm = torch.permute(clip_memory, (1, 0, 2))
            query_embed = self.vision_proj(avg_embeds)
            hs = self.memory(clip_memory_perm, None, query_embed.unsqueeze(0), None)
            # Nx512
            hs = hs.squeeze(0).squeeze(1)
            cls_input = torch.cat((avg_embeds, hs), 1)
            cls_preds = self.cls_head(cls_input)
            cls_preds = cls_preds.view(-1, 4, 18)

            if getattr(self, "dq_aux_binary_head", False):
                native_patches = getattr(self.visual_encoder, "last_native_patches", None)
                global_memory = hs if self.dq_retrieval_fusion == "global_concat" else None
                aux_bin_logits, disease_slots = self.disease_query(
                    image_embeds=image_embeds,
                    avg_embeds=avg_embeds,
                    native_patches=native_patches,
                    clip_memory=clip_memory,
                    global_memory=global_memory,
                )
                self._last_aux_bin_logits = aux_bin_logits
                if disease_slots is not None:
                    image_embeds = torch.cat((image_embeds, disease_slots), dim=1)

            return image_embeds, cls_preds

        global_memory = None
        if self.dq_retrieval_fusion == "global_concat":
            # NxKxC -> KxNxC
            clip_memory_perm = torch.permute(clip_memory, (1, 0, 2))
            query_embed = self.vision_proj(avg_embeds)
            hs = self.memory(clip_memory_perm, None, query_embed.unsqueeze(0), None)
            global_memory = hs.squeeze(0).squeeze(1)

        native_patches = getattr(self.visual_encoder, "last_native_patches", None)
        cls_preds, disease_slots = self.disease_query(
            image_embeds=image_embeds,
            avg_embeds=avg_embeds,
            native_patches=native_patches,
            clip_memory=clip_memory,
            global_memory=global_memory,
        )
        if disease_slots is not None:
            image_embeds = torch.cat((image_embeds, disease_slots), dim=1)
        return image_embeds, cls_preds
        
    def forward(self, image, caption, cls_labels, clip_memory, criterion_cls, base_probs, use_pred_prompt=False, return_aux_loss=False):
        image_embeds, cls_preds = self._encode_and_classify(image, clip_memory)
        pred_prompt_ids = None
        if use_pred_prompt:
            # Match generate(): argmax on raw cls_preds before training logit adjustment
            pred_classes = torch.argmax(cls_preds.detach(), dim=1)
            pred_prompt_ids = self.score_token_ids[pred_classes]
        # logit adjustment
        cls_preds[:, 1, :] += torch.log(torch.from_numpy(base_probs)).view(1, -1).to(image.device)
        loss_cls = criterion_cls(cls_preds, cls_labels)
        
        text = self.tokenizer(caption, padding='longest', truncation=True, return_tensors="pt").to(image.device)
        
        text.input_ids[:,0] = self.tokenizer.bos_token_id
        if pred_prompt_ids is not None:
            n_prompt = pred_prompt_ids.size(1)
            assert self.prompt_length == 1 + n_prompt, (
                f"Expected prompt_length={1 + n_prompt}, got {self.prompt_length}"
            )
            text.input_ids[:, 1 : 1 + n_prompt] = pred_prompt_ids
        
        decoder_targets = text.input_ids.masked_fill(text.input_ids == self.tokenizer.pad_token_id, -100) 
        decoder_targets[:,:self.prompt_length] = -100

        prefix_visual_embeds = (
            getattr(self.disease_query, "last_prefix_slots", None)
            if self.dq_inject_to_prefix
            else None
        )
        cross_attn_prompt_bias = self._build_cross_attn_prompt_bias(num_beams=1)
        extra_decoder_kwargs = (
            {"cross_attn_prompt_bias": cross_attn_prompt_bias}
            if cross_attn_prompt_bias is not None
            else {}
        )

        if prefix_visual_embeds is not None:
            inputs_embeds = self.text_decoder.bert.embeddings.word_embeddings(text.input_ids).clone()
            n_prefix = prefix_visual_embeds.size(1)
            hard_prefix = inputs_embeds[:, 1 : 1 + n_prefix, :]
            if self.training and self.dq_prefix_hard_dropout > 0.0:
                keep_mask = (
                    torch.rand(hard_prefix.size(0), hard_prefix.size(1), 1, device=hard_prefix.device)
                    >= self.dq_prefix_hard_dropout
                ).to(hard_prefix.dtype)
                hard_prefix = hard_prefix * keep_mask
            inputs_embeds[:, 1 : 1 + n_prefix, :] = hard_prefix + prefix_visual_embeds
            decoder_output = self.text_decoder(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=text.attention_mask,
                encoder_hidden_states=image_embeds,
                labels=decoder_targets,
                return_dict=True,
                **extra_decoder_kwargs,
            )
        else:
            decoder_output = self.text_decoder(text.input_ids, 
                                               attention_mask = text.attention_mask, 
                                               encoder_hidden_states = image_embeds,
                                               labels = decoder_targets,
                                               return_dict = True,
                                               **extra_decoder_kwargs,
                                              )   

        aux_loss = None
        aux_metrics = {}
        if getattr(self, "dq_aux_binary_head", False) and getattr(self, "_last_aux_bin_logits", None) is not None:
            loss_dq_bin = self.disease_query.compute_aux_binary_loss(
                self._last_aux_bin_logits, cls_labels
            )
            aux_loss = self.dq_aux_binary_loss_weight * loss_dq_bin
            aux_metrics["loss_dq_bin"] = float(loss_dq_bin.detach().item())
            if getattr(self, "dq_cross_attn_bias_alphas", None) is not None:
                aux_metrics["alphas"] = [
                    round(float(v), 4)
                    for v in torch.clamp(self.dq_cross_attn_bias_alphas.detach(), min=0.0).tolist()
                ]

        if self.training and self.cf_margin_weight > 0.0 and image_embeds.size(0) > 1:
            fake_image_embeds = torch.roll(image_embeds, shifts=1, dims=0)
            if prefix_visual_embeds is not None:
                fake_decoder_output = self.text_decoder(
                    input_ids=None,
                    inputs_embeds=inputs_embeds,
                    attention_mask=text.attention_mask,
                    encoder_hidden_states=fake_image_embeds,
                    labels=None,
                    return_dict=True,
                    **extra_decoder_kwargs,
                )
            else:
                fake_decoder_output = self.text_decoder(
                    text.input_ids,
                    attention_mask=text.attention_mask,
                    encoder_hidden_states=fake_image_embeds,
                    labels=None,
                    return_dict=True,
                    **extra_decoder_kwargs,
                )
            real_logits = decoder_output.logits[:, :-1, :].contiguous()
            fake_logits = fake_decoder_output.logits[:, :-1, :].contiguous()
            shift_labels = decoder_targets[:, 1:].contiguous()
            vocab_size = real_logits.size(-1)
            nll_real = F.cross_entropy(
                real_logits.view(-1, vocab_size),
                shift_labels.view(-1),
                reduction="none",
                ignore_index=-100,
            ).view(shift_labels.size())
            nll_fake = F.cross_entropy(
                fake_logits.view(-1, vocab_size),
                shift_labels.view(-1),
                reduction="none",
                ignore_index=-100,
            ).view(shift_labels.size())
            valid_mask = shift_labels != -100
            safe_labels = shift_labels.clamp_min(0)
            target_mask = valid_mask & self.cf_target_token_mask[safe_labels]
            lat_mask = valid_mask & self.cf_lat_token_mask[safe_labels]
            gap = nll_fake - nll_real
            if target_mask.any():
                loss_cf_raw = F.relu(self.cf_margin - gap[target_mask]).mean()
                cf_gap_val = float(gap[target_mask].detach().mean().item())
            else:
                loss_cf_raw = 0.0 * decoder_output.logits.sum()
                cf_gap_val = 0.0
            loss_cf = self.cf_margin_weight * loss_cf_raw
            aux_loss = loss_cf if aux_loss is None else (aux_loss + loss_cf)
            aux_metrics["loss_cf"] = float(loss_cf.detach().item())
            aux_metrics["cf_gap"] = cf_gap_val
            if lat_mask.any():
                aux_metrics["cf_lat_gap"] = float(gap[lat_mask].detach().mean().item())

        self.last_aux_loss = aux_loss.detach() if aux_loss is not None else None
        self.last_aux_metrics = aux_metrics
          
        loss_lm = decoder_output.loss
        if return_aux_loss:
            return loss_lm, loss_cls, aux_loss
        return loss_lm, loss_cls
        
    def generate(self, image, clip_memory, sample=False, num_beams=3, max_length=100, min_length=10, top_p=0.9, repetition_penalty=1.0):
        image_embeds, cls_preds = self._encode_and_classify(image, clip_memory)

        # classification branch
        cls_preds = F.softmax(cls_preds, dim=1)
        cls_preds_logits = cls_preds[:, 1, :14]
        cls_preds = torch.argmax(cls_preds, dim=1).cpu().numpy().tolist()

        prompts = []
        for j in range(len(cls_preds)):
            prompt = ' '.join([SCORES[c] for c in cls_preds[j]])+' '
            prompts.append(prompt)

        if not sample:
            image_embeds = image_embeds.repeat_interleave(num_beams,dim=0)
            
        image_atts = torch.ones(image_embeds.size()[:-1],dtype=torch.long).to(image.device)
        model_kwargs = {"encoder_hidden_states": image_embeds, "encoder_attention_mask":image_atts}
        prefix_visual_embeds = (
            getattr(self.disease_query, "last_prefix_slots", None)
            if self.dq_inject_to_prefix
            else None
        )
        if prefix_visual_embeds is not None:
            if not sample:
                prefix_visual_embeds = prefix_visual_embeds.repeat_interleave(num_beams, dim=0)
            model_kwargs["prefix_visual_embeds"] = prefix_visual_embeds
        cross_attn_prompt_bias = self._build_cross_attn_prompt_bias(
            num_beams=1 if sample else num_beams
        )
        if cross_attn_prompt_bias is not None:
            model_kwargs["cross_attn_prompt_bias"] = cross_attn_prompt_bias
        
        text = self.tokenizer(prompts, return_tensors="pt")
        input_ids = text.input_ids.to(image.device)
        attn_masks = text.attention_mask.to(image.device)
        input_ids[:,0] = self.tokenizer.bos_token_id
        input_ids = input_ids[:, :-1] 
        attn_masks = attn_masks[:, :-1] 
        
        #beam search
        outputs = self.text_decoder.generate(input_ids=input_ids,
                                             min_length=min_length, # 4.25 Transformers
                                             max_new_tokens=max_length,
                                             num_beams=num_beams,
                                             eos_token_id=self.tokenizer.sep_token_id,
                                             pad_token_id=self.tokenizer.pad_token_id, 
                                             repetition_penalty=repetition_penalty,
                                             attention_mask = attn_masks,
                                             **model_kwargs)            
            
        captions = []    
        for i, output in enumerate(outputs):
            caption = self.tokenizer.decode(output, skip_special_tokens=True)    
            captions.append(caption[len(prompts[i]):])
        return captions, cls_preds, cls_preds_logits

def blip_decoder(args, tokenizer, **kwargs):
    model = BLIP_Decoder(args, tokenizer, **kwargs)
    return model    
    
