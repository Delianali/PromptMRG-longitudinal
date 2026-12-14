import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import json

from .medical_dataset import generation_train, generation_eval, load_clip_features
from models.rad_dino_visual import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    RAD_DINO_MEAN,
    RAD_DINO_STD,
)


def build_visual_transforms(args, visual_cfg=None):
    """Build train/eval image transforms matching the active visual encoder."""
    if (
        visual_cfg
        and visual_cfg.get("enabled", False)
        and str(visual_cfg.get("type", "")).lower() == "rad_dino"
    ):
        size = int(visual_cfg.get("image_size", 518))
        transform_train = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomRotation(5),
            transforms.ToTensor(),
            transforms.Normalize(RAD_DINO_MEAN, RAD_DINO_STD),
        ])
        transform_test = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(RAD_DINO_MEAN, RAD_DINO_STD),
        ])
        return transform_train, transform_test

    transform_train = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(args.image_size),
        transforms.RandomRotation(degrees=5),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transform_train, transform_test


def create_dataset(dataset, tokenizer, args, visual_cfg=None):
    transform_train, transform_test = build_visual_transforms(args, visual_cfg)

    if dataset =='generation_iu_xray':
        train_dataset = generation_train(transform_train, args.image_dir, args.ann_path, tokenizer, dataset='iu_xray', args=args)
        val_dataset = generation_eval(transform_test, args.image_dir, args.ann_path, tokenizer, split='val', dataset='iu_xray', args=args)
        test_dataset = generation_eval(transform_test, args.image_dir, args.ann_path, tokenizer, split='test', dataset='iu_xray', args=args)
        return train_dataset, val_dataset, test_dataset

    elif dataset =='generation_mimic_cxr':
        retrieval_source = getattr(args, 'retrieval_source', 'clip') if args is not None else 'clip'
        features_path = getattr(args, 'clip_features_path', None) if args is not None else None
        shared_clip_features = load_clip_features(retrieval_source, features_path)
        train_dataset = generation_train(transform_train, args.image_dir, args.ann_path, tokenizer, dataset='mimic_cxr', args=args, shared_clip_features=shared_clip_features)
        val_dataset = generation_eval(transform_test, args.image_dir, args.ann_path, tokenizer, split='val', dataset='mimic_cxr', args=args, shared_clip_features=shared_clip_features)
        test_dataset = generation_eval(transform_test, args.image_dir, args.ann_path, tokenizer, split='test', dataset='mimic_cxr', args=args, shared_clip_features=shared_clip_features)
        return train_dataset, val_dataset, test_dataset
    
def create_dataset_test(dataset, tokenizer, args, visual_cfg=None):
    _, transform_test = build_visual_transforms(args, visual_cfg)

    if dataset =='generation_iu_xray':
        test_dataset = generation_eval(transform_test, args.image_dir, args.ann_path, tokenizer, split='test', dataset='iu_xray', args=args)
        return test_dataset
    elif dataset =='generation_mimic_cxr':
        test_dataset = generation_eval(transform_test, args.image_dir, args.ann_path, tokenizer, split='test', dataset='mimic_cxr', args=args)
        return test_dataset

def create_sampler(datasets, shuffles, num_tasks, global_rank):
    samplers = []
    for dataset,shuffle in zip(datasets,shuffles):
        sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=num_tasks, rank=global_rank, shuffle=shuffle)
        samplers.append(sampler)
    return samplers     

def create_loader(datasets, samplers, batch_size, num_workers, is_trains, collate_fns):
    loaders = []
    for dataset,sampler,bs,n_worker,is_train,collate_fn in zip(datasets,samplers,batch_size,num_workers,is_trains,collate_fns):
        if is_train:
            shuffle = (sampler is None)
            drop_last = True
        else:
            shuffle = False
            drop_last = False
        loader = DataLoader(
            dataset,
            batch_size=bs,
            num_workers=n_worker,
            pin_memory=True,
            sampler=sampler,
            shuffle=shuffle,
            collate_fn=collate_fn,
            drop_last=drop_last,
        )              
        loaders.append(loader)
    return loaders    

