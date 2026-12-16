import os, json
import torch
from torch import nn
import argparse
import numpy as np
from modules.metrics import compute_scores
from modules.trainer import Trainer
from models.blip import blip_decoder
from models.rad_dino_visual import add_visual_backbone_args, resolve_visual_backbone_config
from models.disease_query import add_disease_query_args, resolve_disease_query_config
import torch.distributed as dist
from dataset import create_dataset 
from dataset import create_sampler 
from dataset import create_loader 
from modules import utils
from transformers import BertTokenizer 

os.environ['TOKENIZERS_PARALLELISM'] = 'True'

def parse_agrs():
    parser = argparse.ArgumentParser()

    # Data input settings
    parser.add_argument('--image_dir', type=str, default='data/mimic_cxr/images/', help='the path to the directory containing the data.')
    parser.add_argument('--ann_path', type=str, default='data/mimic_cxr/mimic_annotation_promptmrg.json', help='the path to the directory containing the data.')
    parser.add_argument('--image_size', type=int, default=224, help='input image size')

    # Data loader settings
    parser.add_argument('--dataset_name', type=str, default='mimic_cxr', choices=['iu_xray', 'mimic_cxr'], help='the dataset to be used.')
    parser.add_argument('--threshold', type=int, default=10, help='the cut off frequency for the words.')
    parser.add_argument('--num_workers', type=int, default=2, help='the number of workers for dataloader.')
    parser.add_argument('--batch_size', type=int, default=16, help='the number of samples for a batch')

    # Model settings 
    parser.add_argument('--load_pretrained', type=str, default=None, help='pretrained path if any')

    # Sample related
    parser.add_argument('--beam_size', type=int, default=3, help='the beam size when beam searching.')
    parser.add_argument('--gen_max_len', type=int, default=150, help='the maximum token length for text generation.')
    parser.add_argument('--gen_min_len', type=int, default=100, help='the minimum token length for text generation.')

    # Trainer settings
    parser.add_argument('--n_gpu', type=int, default=1, help='the number of gpus to be used.')
    parser.add_argument('--epochs', type=int, default=10, help='the number of training epochs.')
    parser.add_argument('--save_dir', type=str, default='results/promptmrg', help='the path to save the models.')
    parser.add_argument('--monitor_metric', type=str, default='ce_f1', help='the metric to be monitored.')

    # Optimization
    parser.add_argument('--init_lr', type=float, default=5e-5, help='.')
    parser.add_argument('--min_lr', type=float, default=5e-6, help='.')
    parser.add_argument('--warmup_lr', type=float, default=5e-7, help='.')
    parser.add_argument('--cross_attn_lr_mult', type=float, default=1.0, help='Learning rate multiplier for decoder crossattention parameters.')
    parser.add_argument('--cross_attn_min_lr', type=float, default=None, help='Optional cosine-decay min_lr for crossattention parameters; defaults to --min_lr.')
    parser.add_argument('--cross_attn_sparse_type', type=str, default='softmax', choices=['softmax', 'entmax15'], help='Cross-attention normalization type.')
    parser.add_argument('--cross_attn_learnable_temp', action='store_true', default=False, help='Enable learnable per-head temperature for cross-attention.')
    parser.add_argument('--cross_attn_gate_type', type=str, default='none', choices=['none', 'head', 'channel'], help='Adaptive residual gating type for cross-attention.')
    parser.add_argument('--cross_attn_gate_scale', type=float, default=2.0, help='Upper bound scale for sigmoid residual gate.')
    parser.add_argument('--cross_attn_v2_layers', type=str, default='all', help='Comma-separated decoder layer indices for v2 cross-attention, or "all".')
    parser.add_argument('--cross_norm_gate', action='store_true', default=False, help='Enable normalized gated fusion for decoder cross-attention.')
    parser.add_argument('--cross_norm_gate_min', type=float, default=0.05, help='Lower bound for cross_norm_gate.')
    parser.add_argument('--cross_norm_gate_max', type=float, default=0.50, help='Upper bound for cross_norm_gate.')
    parser.add_argument('--cross_norm_gate_init', type=float, default=0.10, help='Initial value for cross_norm_gate.')
    parser.add_argument('--cross_norm_gate_lr_mult', type=float, default=10.0, help='Learning rate multiplier for cross_norm_gate scalars.')
    parser.add_argument('--cross_norm_gate_layers', type=str, default='all', help='Comma-separated decoder layer indices for cross_norm_gate, or "all".')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='the weight decay.')
    parser.add_argument('--warmup_steps', type=int, default=2000, help='.')

    # Others
    parser.add_argument('--seed', type=int, default=9233, help='.')
    parser.add_argument('--distributed', default=True, type=bool)
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed     training')
    parser.add_argument('--device', default='cuda')

    # cls head
    parser.add_argument('--cls_weight', type=float, default=4, help='Loss weight of classification branch.')
    parser.add_argument('--clip_k', type=int, default=21, help='Number of retrieved reports from database.')
    parser.add_argument('--retrieval_source', type=str, default='clip', choices=['clip', 'medclip'], help='Retrieval feature source for clip_memory: clip (default PromptMRG) or medclip.')
    parser.add_argument('--clip_features_path', type=str, default=None, help='Optional override path to retrieval text features; defaults based on --retrieval_source.')
    parser.add_argument('--pred_prompt_start_epoch', type=int, default=0, help='1-based epoch from which to feed classifier-predicted discrete prompt tokens into the decoder during training (<=0 disables).')
    parser.add_argument('--cf_margin_weight', type=float, default=0.0, help='Weight of counterfactual image-swap margin loss (<=0 disables).')
    parser.add_argument('--cf_margin', type=float, default=0.5, help='Hinge margin in nats for (NLL_fake - NLL_real).')
    parser.add_argument('--cf_token_scope', type=str, default='laterality_disease', choices=['laterality', 'laterality_disease', 'all_body'], help='Body token subset for counterfactual margin loss.')
    add_visual_backbone_args(parser)
    add_disease_query_args(parser)

    args = parser.parse_args()
    return args

def main():
    # parse arguments
    args = parse_agrs()
    visual_cfg = resolve_visual_backbone_config(args)
    disease_query_cfg = resolve_disease_query_config(args)

    utils.init_distributed_mode(args) # from blip
    device = torch.device(args.device)

    # fix random seeds
    seed = args.seed + utils.get_rank() # from blip
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    # create tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    tokenizer.add_special_tokens({'bos_token': '[DEC]'})
    tokenizer.add_tokens(['[BLA]', '[POS]', '[NEG]', '[UNC]'])

    #### Dataset #### 
    print("Creating dataset...")
    train_dataset, val_dataset, test_dataset = create_dataset('generation_%s'%args.dataset_name, tokenizer, args, visual_cfg=visual_cfg)
    print('number of training samples: %d'%len(train_dataset))
    print('number of validation samples: %d'%len(val_dataset))
    print('number of testing samples: %d'%len(test_dataset))

    # distribution of diseases
    with open('./data/mimic_cxr/base_probs.json', 'r') as f:
        base_probs = json.load(f)
    # normalize
    base_probs = np.array(base_probs) / np.max(base_probs)
    # add extra probs for 4 auxiliry diseases
    base_probs = np.append(base_probs, [1,1,1,1])

    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()            
        samplers = create_sampler([train_dataset,val_dataset,test_dataset], [True,False,False], num_tasks, global_rank)         
        samplers = [samplers[0], None, None]
    else:
        samplers = [None, None, None]

    train_dataloader, val_dataloader, test_dataloader = create_loader([train_dataset, val_dataset, test_dataset], samplers, batch_size=[args.batch_size]*3, num_workers=[4,4,4], is_trains=[True, False, False], collate_fns=[None, None, None]) 

    # build model architecture
    labels_temp = ['[BLA]'] * 18 # for calculate length only
    prompt_temp = ' '.join(labels_temp)+' '
    model = blip_decoder(args, tokenizer, image_size=args.image_size, prompt=prompt_temp, visual_cfg=visual_cfg, disease_query_cfg=disease_query_cfg)
    if args.load_pretrained:
        state_dict = torch.load(args.load_pretrained, map_location="cpu")
        msg = model.load_state_dict(state_dict, strict=False)
        print("load checkpoint from {}: {}".format(args.load_pretrained, msg))

    # get function handles of loss and metrics
    criterion_cls = nn.CrossEntropyLoss()
    metrics = compute_scores

    model = model.to(device)   
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module    

    if visual_cfg["enabled"] and utils.is_main_process():
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "visual_backbone_config.json"), "w", encoding="utf-8") as f:
            json.dump({"visual_backbone": visual_cfg}, f, indent=2)
    if disease_query_cfg["enabled"] and utils.is_main_process():
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "disease_query_config.json"), "w", encoding="utf-8") as f:
            json.dump({"disease_query": disease_query_cfg}, f, indent=2)
    if args.pred_prompt_start_epoch > 0 and utils.is_main_process():
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "pred_prompt_config.json"), "w", encoding="utf-8") as f:
            json.dump({"pred_prompt_start_epoch": int(args.pred_prompt_start_epoch)}, f, indent=2)
    decoder_v2_enabled = (
        args.cross_attn_sparse_type != "softmax"
        or args.cross_attn_learnable_temp
        or args.cross_attn_gate_type != "none"
    )
    if decoder_v2_enabled and utils.is_main_process():
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "decoder_v2_config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "cross_attn_lr_mult": float(args.cross_attn_lr_mult),
                    "cross_attn_sparse_type": args.cross_attn_sparse_type,
                    "cross_attn_learnable_temp": bool(args.cross_attn_learnable_temp),
                    "cross_attn_gate_type": args.cross_attn_gate_type,
                    "cross_attn_gate_scale": float(args.cross_attn_gate_scale),
                    "cross_attn_v2_layers": args.cross_attn_v2_layers,
                },
                f,
                indent=2,
            )
    if args.cross_norm_gate and utils.is_main_process():
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "cross_norm_gate_config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "cross_norm_gate": True,
                    "cross_norm_gate_min": float(args.cross_norm_gate_min),
                    "cross_norm_gate_max": float(args.cross_norm_gate_max),
                    "cross_norm_gate_init": float(args.cross_norm_gate_init),
                    "cross_norm_gate_lr_mult": float(args.cross_norm_gate_lr_mult),
                    "cross_norm_gate_layers": args.cross_norm_gate_layers,
                    "cross_attn_lr_mult": float(args.cross_attn_lr_mult),
                },
                f,
                indent=2,
            )
    if args.cf_margin_weight > 0 and utils.is_main_process():
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "cf_margin_config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "cf_margin_weight": float(args.cf_margin_weight),
                    "cf_margin": float(args.cf_margin),
                    "cf_token_scope": str(args.cf_token_scope),
                    "load_pretrained": args.load_pretrained,
                },
                f,
                indent=2,
            )

    max_grad_norm = visual_cfg["max_grad_norm"] if visual_cfg["enabled"] else args.max_grad_norm
    # build trainer and start to train
    trainer = Trainer(model, criterion_cls, base_probs, metrics, args, train_dataloader, val_dataloader, test_dataloader, device, utils.is_main_process, max_grad_norm=max_grad_norm)
    trainer.train()

if __name__ == '__main__':
    main()
