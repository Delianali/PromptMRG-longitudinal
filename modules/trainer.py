import os
from abc import abstractmethod

import time
import torch
import torch.distributed as dist
import pandas as pd
import numpy as np
from numpy import inf
from .metrics_clinical import CheXbertMetrics
import copy
from .optims import LinearWarmupCosineLRScheduler


class BaseTrainer(object):
    def __init__(self, model, criterion_cls, base_probs, metric_ftns, args, device, is_main_process, max_grad_norm=None):
        self.args = args
        self.model = model
        self.device = device
        self.is_main_process = is_main_process
        self.max_grad_norm = max_grad_norm

        self.chexbert_metrics = CheXbertMetrics('./checkpoints/stanford/chexbert/chexbert.pth', args.batch_size, device)

        self.criterion_cls = criterion_cls
        self.base_probs = base_probs
        self.metric_ftns = metric_ftns
        #################
        self.optimizer = None
        num_parameters = 0
        cross_attn_lr_mult = float(getattr(self.args, "cross_attn_lr_mult", 1.0))
        cross_attn_min_lr = getattr(self.args, "cross_attn_min_lr", None)
        cross_norm_gate_enabled = bool(getattr(self.args, "cross_norm_gate", False))
        cross_norm_gate_lr_mult = float(getattr(self.args, "cross_norm_gate_lr_mult", 10.0))

        if cross_attn_lr_mult != 1.0 or cross_norm_gate_enabled:
            base_wd, base_non_wd = [], []
            cross_wd, cross_non_wd = [], []
            gate_params = []
            base_numel, cross_numel, gate_numel = 0, 0, 0
            for n, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue  # frozen weights
                if "cross_norm_gate_logit" in n:
                    gate_params.append(p)
                    gate_numel += p.data.nelement()
                else:
                    is_non_wd = p.ndim < 2 or "bias" in n or "ln" in n or "bn" in n
                    is_cross = "crossattention" in n
                    if is_cross:
                        (cross_non_wd if is_non_wd else cross_wd).append(p)
                        cross_numel += p.data.nelement()
                    else:
                        (base_non_wd if is_non_wd else base_wd).append(p)
                        base_numel += p.data.nelement()
                num_parameters += p.data.nelement()
            if cross_attn_lr_mult != 1.0:
                assert len(cross_wd) + len(cross_non_wd) > 0, (
                    "cross_attn_lr_mult != 1.0 specified, but no trainable 'crossattention' parameters were found"
                )
            print("number of trainable parameters: {}".format(num_parameters))
            base_init_lr = float(self.args.init_lr)
            base_min_lr = float(self.args.min_lr)
            base_warmup_lr = float(self.args.warmup_lr)
            ca_init_lr = base_init_lr * cross_attn_lr_mult
            ca_min_lr = base_min_lr if cross_attn_min_lr is None else float(cross_attn_min_lr)
            ca_warmup_lr = base_warmup_lr * cross_attn_lr_mult
            gate_init_lr = base_init_lr * cross_norm_gate_lr_mult
            gate_warmup_lr = base_warmup_lr * cross_norm_gate_lr_mult
            optim_params = [
                g for g in (
                    {
                        "params": base_wd,
                        "weight_decay": float(self.args.weight_decay),
                        "init_lr": base_init_lr,
                        "warmup_start_lr": base_warmup_lr,
                        "min_lr": base_min_lr,
                        "group_name": "base_wd",
                    },
                    {
                        "params": base_non_wd,
                        "weight_decay": 0.0,
                        "init_lr": base_init_lr,
                        "warmup_start_lr": base_warmup_lr,
                        "min_lr": base_min_lr,
                        "group_name": "base_non_wd",
                    },
                    {
                        "params": cross_wd,
                        "weight_decay": float(self.args.weight_decay),
                        "init_lr": ca_init_lr,
                        "warmup_start_lr": ca_warmup_lr,
                        "min_lr": ca_min_lr,
                        "group_name": "cross_attn_wd",
                    },
                    {
                        "params": cross_non_wd,
                        "weight_decay": 0.0,
                        "init_lr": ca_init_lr,
                        "warmup_start_lr": ca_warmup_lr,
                        "min_lr": ca_min_lr,
                        "group_name": "cross_attn_non_wd",
                    },
                    {
                        "params": gate_params,
                        "weight_decay": 0.0,
                        "init_lr": gate_init_lr,
                        "warmup_start_lr": gate_warmup_lr,
                        "min_lr": ca_min_lr,
                        "group_name": "cross_norm_gate",
                    },
                ) if g["params"]
            ]
            print(
                "[optim] base_params={} ({:.2e} -> {:.2e} -> {:.2e}), "
                "cross_attn_params={} (mult={}, {:.2e} -> {:.2e} -> {:.2e}), "
                "cross_norm_gate_params={} (mult={}, wd=0.0, {:.2e} -> {:.2e} -> {:.2e})".format(
                    base_numel, base_warmup_lr, base_init_lr, base_min_lr,
                    cross_numel, cross_attn_lr_mult, ca_warmup_lr, ca_init_lr, ca_min_lr,
                    gate_numel, cross_norm_gate_lr_mult, gate_warmup_lr, gate_init_lr, ca_min_lr,
                )
            )
        else:
            p_wd, p_non_wd = [], []
            for n, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue  # frozen weights
                if p.ndim < 2 or "bias" in n or "ln" in n or "bn" in n:
                    p_non_wd.append(p)
                else:
                    p_wd.append(p)
                num_parameters += p.data.nelement()
            print("number of trainable parameters: {}".format(num_parameters))
            optim_params = [
                {
                    "params": p_wd,
                    "weight_decay": float(self.args.weight_decay),
                },
                {"params": p_non_wd, "weight_decay": 0},
            ]
        beta2 = 0.999
        self.optimizer = torch.optim.AdamW(
            optim_params,
            lr=float(self.args.init_lr),
            weight_decay=float(self.args.weight_decay),
            betas=(0.9, beta2),
        )
        #################

        self.epochs = self.args.epochs

        self.mnt_metric = 'val_' + args.monitor_metric

        self.mnt_best = 0 
        self.log_best = {}

        self.start_epoch = 1
        self.checkpoint_dir = args.save_dir

        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)

    @abstractmethod
    def _train_epoch(self, epoch):
        raise NotImplementedError

    def train(self):
        for epoch in range(self.start_epoch, self.epochs + 1):
            if self.args.distributed:
                # for different shuffling
                self.train_dataloader.sampler.set_epoch(epoch)

            result = self._train_epoch_blip(epoch)
            dist.barrier()
            result = self.eval_blip(result)

            # save logged information 
            log = {'epoch': epoch}
            log.update(result)

            # record best
            if self.is_main_process:
                if log[self.mnt_metric] >= self.mnt_best:
                    self.mnt_best = log[self.mnt_metric]
                    self.log_best = copy.deepcopy(log)
                    best_path = os.path.join(self.checkpoint_dir, 'model_best.pth')
                    torch.save(self.model.module.state_dict(), best_path)
                    print("Saving current best to {}".format(best_path))

            # print logged information 
            for key, value in log.items():
                print('\t{:15s}: {}'.format(str(key), value))
            if self.is_main_process:
                raw_model = self.model.module if hasattr(self.model, "module") else self.model
                text_decoder = getattr(raw_model, "text_decoder", None)
                if text_decoder is not None and hasattr(text_decoder, "bert"):
                    gate_vals = []
                    for layer in text_decoder.bert.encoder.layer:
                        ca = getattr(layer, "crossattention", None)
                        if ca is not None and getattr(ca.output, "use_cross_norm_gate", False):
                            gate_vals.append(round(float(ca.output.get_cross_norm_gate_value().item()), 4))
                    if gate_vals:
                        print("[epoch {}] cross_norm_gate: {}".format(epoch, gate_vals))

        if self.is_main_process:
            print('Best results w.r.t {}:'.format(self.mnt_metric))
            for key, value in self.log_best.items():
                print('\t{:15s}: {}'.format(str(key), value))

class Trainer(BaseTrainer):
    def __init__(self, model, criterion_cls, base_probs, metric_ftns, args, train_dataloader, val_dataloader, test_dataloader, device, is_main_process, max_grad_norm=None):
        super(Trainer, self).__init__(model, criterion_cls, base_probs, metric_ftns, args, device, is_main_process, max_grad_norm=max_grad_norm)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.lr_scheduler = LinearWarmupCosineLRScheduler(
            self.optimizer, 
            self.args.epochs, 
            self.args.min_lr, 
            self.args.init_lr, 
            decay_rate=None, 
            warmup_start_lr=self.args.warmup_lr,
            warmup_steps=self.args.warmup_steps,
        )

    def _train_epoch_blip(self, epoch):
        train_loss = 0
        self.model.train()
        pred_start = int(getattr(self.args, "pred_prompt_start_epoch", 0))
        use_pred_prompt = pred_start > 0 and epoch >= pred_start
        if pred_start > 0 and self.is_main_process:
            print(
                "[epoch {}] prompt_mode={} (pred_prompt_start_epoch={})".format(
                    epoch, "pred" if use_pred_prompt else "gt", pred_start
                )
            )
        for batch_idx, (images, captions, cls_labels, clip_memory) in enumerate(self.train_dataloader):
            images = images.to(self.device)
            cls_labels = cls_labels.to(self.device)
            clip_memory = clip_memory.to(self.device)
            self.lr_scheduler.step(cur_epoch=epoch, cur_step=batch_idx)
            loss_lm, loss_cls, aux_loss = self.model(
                images,
                captions,
                cls_labels,
                clip_memory,
                self.criterion_cls,
                self.base_probs,
                use_pred_prompt=use_pred_prompt,
                return_aux_loss=True,
            )
            raw_model = self.model.module if hasattr(self.model, "module") else self.model
            loss = loss_lm + self.args.cls_weight*loss_cls
            if aux_loss is not None:
                loss = loss + aux_loss
            if batch_idx%10 == 0:
                aux_metrics = getattr(raw_model, "last_aux_metrics", None) or {}
                aux_parts = []
                if "loss_dq_bin" in aux_metrics:
                    aux_parts.append("loss_dq_bin: {:.4f}".format(aux_metrics["loss_dq_bin"]))
                if "alphas" in aux_metrics:
                    aux_parts.append("alphas: {}".format(aux_metrics["alphas"]))
                if "loss_cf" in aux_metrics:
                    aux_parts.append("loss_cf: {:.4f}".format(aux_metrics["loss_cf"]))
                if "cf_gap" in aux_metrics:
                    aux_parts.append("cf_gap: {:+.4f}".format(aux_metrics["cf_gap"]))
                if "cf_lat_gap" in aux_metrics:
                    aux_parts.append("cf_lat_gap: {:+.4f}".format(aux_metrics["cf_lat_gap"]))
                aux_str = (", " + ", ".join(aux_parts)) if aux_parts else ""
                if len(self.optimizer.param_groups) > 2:
                    lr_map = {g.get("group_name", str(i)): g["lr"] for i, g in enumerate(self.optimizer.param_groups)}
                    lr_base = lr_map.get("base_wd", self.optimizer.param_groups[0]["lr"])
                    lr_cross = lr_map.get("cross_attn_wd", self.optimizer.param_groups[-1]["lr"])
                    print("{}/{} loss: {}, loss_lm: {}, loss_cls: {}{}, lr_base: {:.2e}, lr_cross: {:.2e}".format(
                        batch_idx, len(self.train_dataloader), loss.item(), loss_lm.item(), self.args.cls_weight*loss_cls.item(), aux_str, lr_base, lr_cross
                    ))
                else:
                    print("{}/{} loss: {}, loss_lm: {}, loss_cls: {}{}".format(batch_idx, len(self.train_dataloader), loss.item(), loss_lm.item(), self.args.cls_weight*loss_cls.item(), aux_str))
            train_loss += loss.item()
            loss.backward()
            if self.max_grad_norm is not None and self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.max_grad_norm))
            else:
                torch.nn.utils.clip_grad_value_(self.model.parameters(), 0.1)
            self.optimizer.step()
            self.optimizer.zero_grad()
        log = {'train_loss': train_loss / len(self.train_dataloader)}

        return log

    def eval_blip(self, log):
        self.model.module.eval()

        logits = []
        counts = []
        with torch.no_grad():
            val_gts, val_res = [], []
            for batch_idx, (images, captions, cls_labels, clip_memory) in enumerate(self.val_dataloader):
                images = images.to(self.device) 
                cls_labels = cls_labels.to(self.device)
                clip_memory = clip_memory.to(self.device)
                ground_truths = captions
                reports, cls_preds, cls_preds_logits = self.model.module.generate(images, clip_memory, sample=False, num_beams=self.args.beam_size, max_length=self.args.gen_max_len, min_length=self.args.gen_min_len)
                ## logit adjustment
                cls_labels = (cls_labels==1).float()
                logit = cls_preds_logits*cls_labels
                logits.append(logit.cpu().numpy())
                counts.append(cls_labels.cpu().numpy())

                val_res.extend(reports)
                val_gts.extend(ground_truths)

            #######
            logits = np.concatenate(logits, axis=0)
            counts = np.concatenate(counts, axis=0)
            logits = np.sum(logits, 0)
            counts = np.sum(counts, 0)
            logits = logits / counts
            logits /= np.max(logits)
            logits = np.append(logits, [1,1,1,1]) # 4 auxiliary diseases
            #######
            self.base_probs = logits # update class distribution
            val_met = self.metric_ftns({i: [gt] for i, gt in enumerate(val_gts)},
                                       {i: [re] for i, re in enumerate(val_res)})
            val_ce = self.chexbert_metrics.compute(val_gts, val_res)
            log.update(**{'val_' + k: v for k, v in val_met.items()})
            log.update(**{'val_' + k: v for k, v in val_ce.items()})

        with torch.no_grad():
            test_gts, test_res = [], []
            for batch_idx, (images, captions, cls_labels, clip_memory) in enumerate(self.test_dataloader):
                images = images.to(self.device) 
                cls_labels = cls_labels.numpy().tolist()
                clip_memory = clip_memory.to(self.device) 
                ground_truths = captions
                reports, _, _ = self.model.module.generate(images, clip_memory, sample=False, num_beams=self.args.beam_size, max_length=self.args.gen_max_len, min_length=self.args.gen_min_len)

                test_res.extend(reports)
                test_gts.extend(ground_truths)
            test_met = self.metric_ftns({i: [gt] for i, gt in enumerate(test_gts)},
                                        {i: [re] for i, re in enumerate(test_res)})
            test_ce = self.chexbert_metrics.compute(test_gts, test_res)
            log.update(**{'test_' + k: v for k, v in test_met.items()})
            log.update(**{'test_' + k: v for k, v in test_ce.items()})
        return log

    
