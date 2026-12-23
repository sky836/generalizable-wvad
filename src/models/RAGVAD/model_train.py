import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
project_root2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root2))

import datetime
import logging

import random
import torch
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset, RandomSampler
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard.writer import SummaryWriter
from torchinfo import summary
from itertools import cycle
import numpy as np
from calflops import calculate_flops

from RTFM.model import rtfm
from CLIP_TSA.model import clip_tsa
from IFS_VAD.model import ifs_vad
from PLOVAD.model import plovad
from VadCLIP.model import vadclip
from URDMU.model import urdmu
from TPWNG.model import tpwng
from utils.dataset import MsadDataset, UBDataset, UCFDataset, XDDataset2
from utils.tools import get_batch_label, get_prompt_text, print_args
from utils.device_config import Get_device
import RAGVAD.model_option as model_option
from RAGVAD.model_test import SaveTrainFrameScores, Test, Test_cls

def train(logger, model, normal_loader, anomaly_loader, testloader, train_loader, args, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-{args.dataset}-{now}")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-{args.dataset}-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)

    gt = np.load(args.gt_path)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.wd)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    ap_best = 0
    best_index = {'ap_best':0, 'epoch':-1, 'step':-1}

    if args.model_name == 'vadclip':
        test = Test_cls
    else:
        test = Test

    AUC, AP = test(args, model, testloader, args.visual_length, gt, device, logger)

    SaveTrainFrameScores(args, model, train_loader, args.visual_length, device, index=0)

    global_step = 0
    for e in range(args.max_epoch):
        model.train()
        normal_iter = cycle(normal_loader)
        anomaly_iter = cycle(anomaly_loader)
        for i in range(max(len(normal_loader), len(anomaly_loader))):
            global_step += 1
            normal_features, normal_label, normal_lengths, _ = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths, _ = next(anomaly_iter)
            text_labels_list = list(normal_label) + list(anomaly_label)

            if args.label_map != None:
                text_labels = get_batch_label(text_labels_list, args.prompt_text, args.label_map).to(device)
            else:
                text_labels = None

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device).float()
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)

            model.flag = 'Train'

            if args.model_name in ['vadclip', 'plovad']:
                loss = model.forward_loss(visual_features, text_labels, feat_lengths)
            elif args.model_name == 'tpwng':
                loss = model.forward_loss(visual_features, text_labels_list)
            else:
                loss = model.forward_loss(visual_features)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step = i * normal_loader.batch_size * 2
            if step % 1280 == 0 and step != 0:
                logger.info('epoch: %d | step: %d | loss: %.4f', e + 1, step, loss.item())
                AUC, AP = test(args, model, testloader, args.visual_length, gt, device, logger)
                
                writer.add_scalar(scalar_value=loss.item(), global_step=global_step, tag='train/Loss')
                writer.add_scalar(scalar_value=AUC, global_step=global_step, tag='test/AUC1')
                writer.add_scalar(scalar_value=AP, global_step=global_step, tag='test/AP1')

                if args.dataset != 'XD':
                    AP = AUC

                if AP > ap_best:
                    ap_best = AP 
                    best_index['ap_best'] = ap_best
                    best_index['epoch'] = e
                    best_index['step'] = step
                    checkpoint = {'model_state_dict': model.state_dict()}
                    torch.save(checkpoint, checkpoint_path + '/checkpoint.pth')
                
        scheduler.step()        

        SaveTrainFrameScores(args, model, train_loader, args.visual_length, device, index=e+1)

        checkpoint = torch.load(checkpoint_path + '/checkpoint.pth')
        model.load_state_dict(checkpoint['model_state_dict'])

    logger.info('best ap: %.4f, epoch: %d, step: %d', best_index["ap_best"], best_index["epoch"], best_index["step"])

def train_with_aug(logger, model, normal_loader, normal_loader_sample, anomaly_loader, anomaly_loader_sample, testloader, args, label_map, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-UCFCrime-{now}")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-UCFCrime-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)

    gt = np.load(args.gt_path)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.wd)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    ap_best = 0
    best_index = {'ap_best':0, 'epoch':-1, 'step':-1}

    if args.model_name == 'vadclip':
        test = Test_cls
    else:
        test = Test

    AUC, AP = test(args, model, testloader, args.visual_length, gt, device, logger)

    len_normal_r, len_normal_s, len_anomaly_r, len_anomaly_s = len(normal_loader), len(normal_loader_sample), len(anomaly_loader), len(anomaly_loader_sample)
    L = max(len_normal_r, len_normal_s, len_anomaly_r, len_anomaly_s)

    global_step = 0
    for e in range(args.max_epoch):
        model.train()
        n_iter, ns_iter, a_iter, as_iter = cycle(normal_loader), cycle(normal_loader_sample), cycle(anomaly_loader), cycle(anomaly_loader_sample)
        for i in range(L):
            global_step += 1
            normal_features, normal_label, normal_lengths = next(n_iter)
            normal_features_sample, normal_label_sample, normal_lengths_sample = next(ns_iter)
            anomaly_features, anomaly_label, anomaly_lengths = next(a_iter)
            anomaly_features_sample, anomaly_label_sample, anomaly_lengths_sample = next(as_iter)

            text_labels_list = list(normal_label) + list(normal_label_sample) + list(anomaly_label) + list(anomaly_label_sample)

            if args.label_map != None:
                text_labels = get_batch_label(text_labels_list, args.prompt_text, args.label_map).to(device)
            else:
                text_labels = None

            visual_features = torch.cat([normal_features, normal_features_sample, anomaly_features, anomaly_features_sample], dim=0).to(device)
            feat_lengths = torch.cat([normal_lengths, normal_lengths_sample, anomaly_lengths, anomaly_lengths_sample], dim=0).to(device)

            model.flag = 'Train'

            if args.model_name in ['vadclip', 'plovad']:
                loss = model.forward_loss(visual_features, text_labels, feat_lengths)
            elif args.model_name == 'tpwng':
                loss = model.forward_loss(visual_features, text_labels_list)
            else:
                loss = model.forward_loss(visual_features)

            # if args.traing_mode == 0:
            #     loss = model.forward_loss(visual_features, feat_lengths, multi_label)
            # elif args.traing_mode == 1:
            #     loss = model.forward_loss(visual_features)
            # elif args.traing_mode == 2:
            #     text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)
            #     loss = model.forward_loss(visual_features, text_labels, feat_lengths)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step = i * normal_loader.batch_size * 2
            if step % 1280 == 0 and step != 0:
                logger.info('epoch: %d | step: %d | loss: %.4f', e + 1, step, loss.item())
                AUC, AP = test(args, model, testloader, args.visual_length, gt, device, logger)
                
                writer.add_scalar(scalar_value=loss.item(), global_step=global_step, tag='train/Loss')
                writer.add_scalar(scalar_value=AUC, global_step=global_step, tag='test/AUC1')
                writer.add_scalar(scalar_value=AP, global_step=global_step, tag='test/AP1')

                if args.dataset != 'XD':
                    AP = AUC

                if AP > ap_best:
                    ap_best = AP 
                    best_index['ap_best'] = ap_best
                    best_index['epoch'] = e
                    best_index['step'] = step
                    checkpoint = {'model_state_dict': model.state_dict()}
                    torch.save(checkpoint, checkpoint_path + '/checkpoint.pth')
                
        scheduler.step()        

        checkpoint = torch.load(checkpoint_path + '/checkpoint.pth')
        model.load_state_dict(checkpoint['model_state_dict'])

    logger.info('best ap: %.4f, epoch: %d, step: %d', best_index["ap_best"], best_index["epoch"], best_index["step"])

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed) 
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def calculate_model_complexity(model, input_shape, device, logger):
    model.flag = 'Test'
    logger.info("=" * 60)
    logger.info("模型结构分析")
    logger.info("=" * 60)

    # Create dummy inputs
    batch_size, seq_len, feat_dim = input_shape
    dummy_visual = torch.randn(batch_size, seq_len, feat_dim).to(device)
    dummy_lengths = torch.tensor([seq_len] * batch_size, dtype=torch.long).to(device)
    dummy_text = ["normal"] * batch_size  # Fixed text

    # Wrap the model for torchinfo and calflops to avoid string inputs
    class WrappedModel(nn.Module):
        def __init__(self, model, text_input, lengths):
            super().__init__()
            self.model = model
            self.text_input = text_input
            self.lengths = lengths

        def forward(self, visual):
            if args.model_name == 'vadclip':
                return self.model.forward_test(visual, self.lengths)
            else:
                return self.model.forward_test(visual)

    wrapped_model = WrappedModel(model, dummy_text, dummy_lengths)

    # Print the model architecture
    # logger.info("Model architecture:")
    # summary_str = summary(
    #     wrapped_model,
    #     input_size=(batch_size, seq_len, feat_dim),
    #     verbose=2,
    #     depth=1,
    #     col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds"],
    #     col_width=20,
    #     row_settings=["var_names"]
    # )
    # logger.info(summary_str)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"总参数量: {total_params:,}")
    logger.info(f"可训练参数量: {trainable_params:,}")
    logger.info(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB (假设 float32 每参数4字节)")

    # Compute FLOPs
    flops = macs = flops_params = -1
    flops, macs, flops_params = calculate_flops(wrapped_model, input_shape, print_detailed=False, print_results=False)
    logger.info("FLOPs 计算结果：")
    logger.info(f"  FLOPs       : {flops} ")
    logger.info(f"  MACs        : {macs}")
    logger.info(f"  FLOPs params: {flops_params}")

    # GPU memory use when running on CUDA
    max_memory = None
    model.eval()
    with torch.no_grad():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        if args.model_name == 'vadclip':
            _ = model.forward_test(dummy_visual, dummy_lengths)
        else:
            _ = model.forward_test(dummy_visual)

        if torch.cuda.is_available():
            max_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
            logger.info(f"GPU 显存峰值使用: {max_memory:.2f} MB")

    logger.info("=" * 60)

    return total_params, trainable_params, flops, macs, flops_params, max_memory

if __name__ == '__main__':
    args = model_option.parser.parse_args()
    device = Get_device(args)
    setup_seed(args.seed)

    checkpoint_dir = os.path.dirname(args.checkpoint_path)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.StreamHandler()])
    logger = logging.getLogger(__name__)
    print_args(args, logger)

    cls_list_ucf = ['Normal', 'Abuse', 'Arrest', 'Arson', 'Assault','Burglary', 'Explosion', 'Fighting', 'RoadAccidents','Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism']
    cls_list_xd = ['A','B1','B2','B4','B5','B6','G']
    cls_list_msad = ['normal', 'assault', 'explosion', 'fighting', 'fire', 'object_falling', 'people_falling', 'robbery', 'shooting', 'traffic_accident', 'vandalism', 'water_incident']
    cls_list_ub = ['normal', 'abnormal_scene_27_scenario_8','abnormal_scene_13_scenario_6','abnormal_scene_3_scenario_4','abnormal_scene_20_scenario_8','abnormal_scene_4_scenario_10','abnormal_scene_12_scenario_6','abnormal_scene_3_scenario_7','abnormal_scene_14_scenario_3','abnormal_scene_8_scenario_4_fog','abnormal_scene_27_scenario_5','abnormal_scene_29_scenario_5','abnormal_scene_23_scenario_5','abnormal_scene_25_scenario_5','abnormal_scene_11_scenario_5','abnormal_scene_9_scenario_2','abnormal_scene_25_scenario_7','abnormal_scene_21_scenario_7','abnormal_scene_20_scenario_5','abnormal_scene_26_scenario_8','abnormal_scene_4_scenario_2','abnormal_scene_2_scenario_3','abnormal_scene_14_scenario_4','abnormal_scene_19_scenario_4','abnormal_scene_19_scenario_3','abnormal_scene_3_scenario_5','abnormal_scene_9_scenario_1','abnormal_scene_19_scenario_2','abnormal_scene_18_scenario_4','abnormal_scene_21_scenario_9','abnormal_scene_11_scenario_4_fog','abnormal_scene_22_scenario_7','abnormal_scene_1_scenario_3','abnormal_scene_17_scenario_8','abnormal_scene_11_scenario_7','abnormal_scene_22_scenario_6','abnormal_scene_21_scenario_6','abnormal_scene_6_scenario_4','abnormal_scene_25_scenario_8','abnormal_scene_18_scenario_1','abnormal_scene_8_scenario_10','abnormal_scene_12_scenario_7','abnormal_scene_29_scenario_8','abnormal_scene_22_scenario_8','abnormal_scene_16_scenario_7','abnormal_scene_27_scenario_7','abnormal_scene_27_scenario_6','abnormal_scene_6_scenario_7','abnormal_scene_24_scenario_7','abnormal_scene_9_scenario_4','abnormal_scene_12_scenario_5','abnormal_scene_21_scenario_5','abnormal_scene_9_scenario_3_fog','abnormal_scene_26_scenario_6','abnormal_scene_16_scenario_5','abnormal_scene_8_scenario_6','abnormal_scene_23_scenario_6','abnormal_scene_24_scenario_5','abnormal_scene_14_scenario_2','abnormal_scene_11_scenario_3','abnormal_scene_18_scenario_3','abnormal_scene_16_scenario_6','abnormal_scene_29_scenario_6','abnormal_scene_4_scenario_8','abnormal_scene_11_scenario_3_fog','abnormal_scene_19_scenario_1','abnormal_scene_20_scenario_7','abnormal_scene_22_scenario_9','abnormal_scene_6_scenario_5','abnormal_scene_29_scenario_7','abnormal_scene_8_scenario_3_fog','abnormal_scene_26_scenario_7','abnormal_scene_28_scenario_8','abnormal_scene_18_scenario_2','abnormal_scene_8_scenario_7','abnormal_scene_16_scenario_8','abnormal_scene_5_scenario_3','abnormal_scene_23_scenario_7','abnormal_scene_9_scenario_1_fog','abnormal_scene_20_scenario_9','abnormal_scene_20_scenario_6','abnormal_scene_4_scenario_9','abnormal_scene_4_scenario_5']
    cls_to_id_ucf = {cls: i for i, cls in enumerate(cls_list_ucf)}
    cls_to_id_xd = {cls: i for i, cls in enumerate(cls_list_xd)}
    cls_to_id_msad = {cls: i for i, cls in enumerate(cls_list_msad)}
    cls_to_id_ub = {cls: i for i, cls in enumerate(cls_list_ub)}
    label_map_xd = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})
    label_map_ucf = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    label_map_msad = dict({'Normal': 'normal', 'Assault': 'assault', 'Explosion': 'explosion', 'Fighting': 'fighting', 'Fire': 'fire', 'Object_falling': 'object_falling', 'People_falling': 'people_falling', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Traffic_accident': 'traffic_accident', 'Vandalism': 'vandalism', 'Water_incident': 'water_incident'})

    if args.dataset == 'UCF':
        Dataset = UCFDataset
        cls_list = cls_to_id_ucf
        label_map = label_map_ucf
    elif args.dataset == 'XD':
        Dataset = XDDataset2
        cls_list = cls_to_id_xd
        label_map = label_map_xd
    elif args.dataset == 'MSAD':
        cls_list = cls_to_id_msad
        Dataset = MsadDataset
        label_map = label_map_msad
    elif args.dataset == 'UB':
        Dataset =UBDataset
        cls_list = cls_to_id_ub
        label_map = None
    
    if label_map != None:
        args.prompt_text = get_prompt_text(label_map)
        args.label_map = label_map
    else:
        args.prompt_text = None
        args.label_map = None
    args.cls_list = cls_list

    batch_size = args.batch_size
    if args.data_aug == True:
        batch_size = batch_size//2
        # normal_dataset_sample_noisy = UCFDataset(args.visual_length, args.train_list_sample_noisy, False, True)
        # anomaly_dataset_sample_noisy = UCFDataset(args.visual_length, args.train_list_sample_noisy, False, False)
        normal_dataset_sample_real = Dataset(args.visual_length, args.train_list_sample_real, False, True)
        anomaly_dataset_sample_real = Dataset(args.visual_length, args.train_list_sample_real, False, False)

        all_normal_dataset_sample = ConcatDataset([normal_dataset_sample_real])
        all_anomaly_dataset_sample = ConcatDataset([anomaly_dataset_sample_real])

        subset_size_sample_n = int(len(all_normal_dataset_sample) * args.gen_ratio)
        subset_size_sample_a = int(len(all_anomaly_dataset_sample) * args.gen_ratio)
        sampler_n = RandomSampler(all_normal_dataset_sample, replacement=False, num_samples=subset_size_sample_n)
        sampler_a = RandomSampler(all_anomaly_dataset_sample, replacement=False, num_samples=subset_size_sample_a)

        normal_loader_sample = DataLoader(all_normal_dataset_sample, batch_size=batch_size, sampler=sampler_n, drop_last=True, num_workers=4, pin_memory=True)
        anomaly_loader_sample = DataLoader(all_anomaly_dataset_sample, batch_size=batch_size, sampler=sampler_a, drop_last=True, num_workers=4, pin_memory=True)

    normal_dataset = Dataset(args.visual_length, args.train_list, False, True)
    normal_loader = DataLoader(normal_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    anomaly_dataset = Dataset(args.visual_length, args.train_list, False, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)

    test_dataset = Dataset(args.visual_length, args.test_list, True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    train_dataset = Dataset(args.visual_length, args.train_list, True)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)

    if args.model_name == 'clip_tsa':
        model = clip_tsa(args)
    elif args.model_name == 'ifs_vad':
        model = ifs_vad(args)
    elif args.model_name == 'plovad':
        model = plovad(args)
    elif args.model_name == 'rtfm':
        model = rtfm(args)
    elif args.model_name == 'tpwng':
        model = tpwng(args)
    elif args.model_name == 'urdmu':
        model = urdmu(args)
    elif args.model_name == 'vadclip':
        model = vadclip(args)

    model.to(device)

    input_shape = (1, args.visual_length, args.visual_width)
    calculate_model_complexity(model, input_shape, device, logger)

    if args.data_aug == True:
        train_with_aug(logger, model, normal_loader, normal_loader_sample, anomaly_loader, anomaly_loader_sample, test_loader, args, label_map, device)
    else:
        train(logger, model, normal_loader, anomaly_loader, test_loader, train_loader, args, device)
        

