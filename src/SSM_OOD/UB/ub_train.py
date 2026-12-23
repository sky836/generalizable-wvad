from itertools import cycle
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import datetime
import logging
import os

import torch
import torch_npu
from torch import nn
import torch
import torch_npu
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, RandomSampler
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard.writer import SummaryWriter
import numpy as np
import random

from calflops import calculate_flops
from torchinfo import summary

from MOScoreNet import ScoreNet, baseline
from SSM_OOD.UB.ub_test import test
from utils.dataset import UBDataset, UCFDataset, UCFDataset_read
from utils.tools import get_batch_mask, get_prompt_text, get_batch_label, myAD_loss, print_args
from utils.device_config import Get_device
import SSM_OOD.UB.ub_option as ub_option

def CLASM(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = labels / torch.sum(labels, dim=1, keepdim=True)
    labels = labels.to(device)

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True, dim=0)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)

    milloss = -torch.mean(torch.sum(labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)
    return milloss

def CLAS2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = 1 - labels[:, 0].reshape(labels.shape[0])
    labels = labels.to(device)
    logits = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True)
        tmp = torch.mean(tmp).view(1)
        instance_logits = torch.cat([instance_logits, tmp], dim=0)

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss

def get_padding_mask(length, maxlen, device):
    lengths = torch.zeros(int(length / maxlen) + 1)
    for j in range(int(length / maxlen) + 1):
        if j == 0 and length < maxlen:
            lengths[j] = length
        elif j == 0 and length > maxlen:
            lengths[j] = maxlen
            length -= maxlen
        elif length > maxlen:
            lengths[j] = maxlen
            length -= maxlen
        else:
            lengths[j] = length
    lengths = lengths.to(torch.long)
    padding_mask = get_batch_mask(lengths, maxlen).to(device)
    
    return padding_mask

def log_sigma_loss(loss_values, sigmas, prefix, logger, step, writer, global_step):
    """
    loss_values: (B,) tensor
    sigmas: (B,) tensor
    prefix: string, e.g. "Normal" or "Abnormal"
    logger: tensorboard or wandb
    step: global step
    """

    loss_values = loss_values.detach().cpu()
    sigmas = sigmas.squeeze().detach().cpu()

    # Sort the distinct sigma values
    unique_sigma = torch.unique(sigmas)

    for s in unique_sigma:
        mask = (sigmas == s)
        avg_loss = loss_values[mask].mean().item()
        logger.info(f"{prefix}/sigma_{float(s):.6f}  loss={avg_loss:.6f}  step={step}")
        tag = f"{prefix}/sigma_{float(s):.6f}"
        writer.add_scalar(tag=tag, scalar_value=avg_loss, global_step=global_step)

def train(logger, model, normal_loader, anomaly_loader, testloader, args, label_map, cls_list, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-UB-{now}")
    # log_path = os.path.join(args.log_path, f"{args.model_name}-UB-{now}.log")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-UB-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)

    # model.to(device)
    gt = np.load(args.gt_test_path)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.wd)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    ap_best = 0
    best_index = {'ap_best':0, 'epoch':-1, 'step':-1}

    AUC, AP = test(model, testloader, args.visual_length, gt, device, logger)

    global_step = 0
    for e in range(args.max_epoch):
        model.train()
        normal_iter = cycle(normal_loader)
        anomaly_iter = cycle(anomaly_loader)
        for i in range(max(len(normal_loader), len(anomaly_loader))):
            global_step += 1
            normal_features, normal_label, normal_lengths = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths = next(anomaly_iter)
            text_labels = list(normal_label) + list(anomaly_label)
            # text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)

            model.flag = 'Train'

            loss_b, loss_c, loss_b_samples, loss_c_samples, loss_smooth, loss_sparse = model(visual_features, feat_lengths, data_aug=args.data_aug)

            loss = loss_b  + args.w_c*loss_c + args.w_s*(loss_b_samples + args.w_c*loss_c_samples) + args.w_smooth * loss_smooth + args.w_sparse * loss_sparse
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step = i * normal_loader.batch_size * 2
            if step % 1280 == 0 and step != 0:
                logger.info('epoch: %d | step: %d | loss: %.4f | loss_b: %.4f | loss_c: %.4f | loss_b_samples: %.4f | loss_c_samples: %.4f | loss_smooth: %.4f | loss_sparse: %.4f', 
                            e + 1, step, loss.item(), loss_b.item(), loss_c.item(), loss_b_samples.item(), loss_c_samples.item(), loss_smooth.item(), loss_sparse.item())
                AUC, AP = test(model, testloader, args.visual_length, gt, device, logger)
                
                writer.add_scalar(scalar_value=loss.item(), global_step=global_step, tag='train/Loss')
                writer.add_scalar(scalar_value=loss_b.item(), global_step=global_step, tag='train/loss_b')
                writer.add_scalar(scalar_value=loss_c.item(), global_step=global_step, tag='train/loss_c')
                writer.add_scalar(scalar_value=loss_b_samples.item(), global_step=global_step, tag='train/loss_b_samples')
                writer.add_scalar(scalar_value=loss_c_samples.item(), global_step=global_step, tag='train/loss_c_samples')
                writer.add_scalar(scalar_value=loss_sparse.item(), global_step=global_step, tag='train/loss_sparse')
                writer.add_scalar(scalar_value=loss_smooth.item(), global_step=global_step, tag='train/loss_smooth')
                writer.add_scalar(scalar_value=AUC, global_step=global_step, tag='test/AUC1')
                writer.add_scalar(scalar_value=AP, global_step=global_step, tag='test/AP1')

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

def train_with_aug(logger, model, normal_loader, normal_loader_sample, anomaly_loader, anomaly_loader_sample, testloader, args, label_map, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-UB-{now}")
    # log_path = os.path.join(args.log_path, f"{args.model_name}-UB-{now}.log")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-UB-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)

    # model.to(device)
    gt = np.load(args.gt_test_path)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.wd)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    ap_best = 0
    best_index = {'ap_best':0, 'epoch':-1, 'step':-1}

    AUC, AP = test(model, testloader, args.visual_length, gt, device, logger)

    len_normal_r, len_normal_s, len_anomaly_r, len_anomaly_s = len(normal_loader), len(normal_loader_sample), len(anomaly_loader), len(anomaly_loader_sample)
    L = max(len_normal_r, len_normal_s, len_anomaly_r, len_anomaly_s)

    global_step = 0
    for e in range(args.max_epoch):
        model.train()
        normal_iter = cycle(normal_loader)
        normal_iter_sample = cycle(normal_loader_sample)
        anomaly_iter = cycle(anomaly_loader)
        anomaly_iter_sample = cycle(anomaly_loader_sample)
        for i in range(L):
            global_step += 1
            normal_features, normal_label, normal_lengths = next(normal_iter)
            normal_features_sample, normal_label_sample, normal_lengths_sample = next(normal_iter_sample)
            anomaly_features, anomaly_label, anomaly_lengths = next(anomaly_iter)
            anomaly_features_sample, anomaly_label_sample, anomaly_lengths_sample = next(anomaly_iter_sample)

            visual_features = torch.cat([normal_features, normal_features_sample, anomaly_features, anomaly_features_sample], dim=0).to(device)
            feat_lengths = torch.cat([normal_lengths, normal_lengths_sample, anomaly_lengths, anomaly_lengths_sample], dim=0).to(device)

            model.flag = 'Train'

            loss_b, loss_c, loss_b_samples, loss_c_samples, loss_smooth, loss_sparse = model(visual_features, feat_lengths, data_aug=args.data_aug)

            loss = loss_b  + args.w_c*loss_c + args.w_s*(loss_b_samples + args.w_c*loss_c_samples) + args.w_smooth * loss_smooth + args.w_sparse * loss_sparse
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step = i * normal_loader.batch_size * 2
            if step % 128 == 0 and step != 0:
                logger.info('epoch: %d | step: %d | loss: %.4f | loss_b: %.4f | loss_c: %.4f | loss_b_samples: %.4f | loss_c_samples: %.4f | loss_smooth: %.4f | loss_sparse: %.4f', 
                            e + 1, step, loss.item(), loss_b.item(), loss_c.item(), loss_b_samples.item(), loss_c_samples.item(), loss_smooth.item(), loss_sparse.item())
                AUC, AP = test(model, testloader, args.visual_length, gt, device, logger)
                
                writer.add_scalar(scalar_value=loss.item(), global_step=global_step, tag='train/Loss')
                writer.add_scalar(scalar_value=loss_b.item(), global_step=global_step, tag='train/loss_b')
                writer.add_scalar(scalar_value=loss_c.item(), global_step=global_step, tag='train/loss_c')
                writer.add_scalar(scalar_value=loss_b_samples.item(), global_step=global_step, tag='train/loss_b_samples')
                writer.add_scalar(scalar_value=loss_c_samples.item(), global_step=global_step, tag='train/loss_c_samples')
                writer.add_scalar(scalar_value=loss_sparse.item(), global_step=global_step, tag='train/loss_sparse')
                writer.add_scalar(scalar_value=loss_smooth.item(), global_step=global_step, tag='train/loss_smooth')
                writer.add_scalar(scalar_value=AUC, global_step=global_step, tag='test/AUC1')
                writer.add_scalar(scalar_value=AP, global_step=global_step, tag='test/AP1')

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
    torch.npu.manual_seed(seed) 
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def calculate_model_complexity(model, input_shape, device, logger):
    """
    Compute parameter counts, FLOPs, and GPU memory usage.
    Args:
        model: Model instance.
        input_shape: Input dimensions (batch_size, sequence_length, feature_dim).
        device: Execution device.
        logger: Logger instance.
    Returns:
        total_params: Total parameter count.
        trainable_params: Trainable parameter count.
        flops: FLOPs
        max_memory: GPU memory usage in MB, or None for non-CUDA devices.
    """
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
            return self.model(visual, self.lengths, self.text_input)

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
        if torch.npu.is_available():
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()

        _ = model(dummy_visual, dummy_lengths, dummy_text)

        if torch.npu.is_available():
            max_memory = torch.npu.max_memory_allocated() / 1024 / 1024  # MB
            logger.info(f"GPU 显存峰值使用: {max_memory:.2f} MB")

    logger.info("=" * 60)

    return total_params, trainable_params, flops, macs, flops_params, max_memory

if __name__ == '__main__':
    args = ub_option.parser.parse_args()
    device = Get_device(args)
    setup_seed(args.seed)

    checkpoint_dir = os.path.dirname(args.checkpoint_path)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.StreamHandler()])
    logger = logging.getLogger(__name__)
    print_args(args, logger)

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys() if k != 'Normal')}

    cls_list = [
    'Abuse', 'Arrest', 'Arson', 'Assault',
    'Burglary', 'Explosion', 'Fighting', 'RoadAccidents',
    'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism'
    ]

    batch_size = args.batch_size
    if args.data_aug == True:
        batch_size = batch_size//2
        # normal_dataset_sample_noisy = UBDataset(args.visual_length, args.train_list_sample_noisy, False, True)
        # anomaly_dataset_sample_noisy = UBDataset(args.visual_length, args.train_list_sample_noisy, False, False)
        normal_dataset_sample_real = UBDataset(args.visual_length, args.train_list_sample_real, False, True)
        anomaly_dataset_sample_real = UBDataset(args.visual_length, args.train_list_sample_real, False, False)
        all_normal_dataset_sample = ConcatDataset([normal_dataset_sample_real])
        all_anomaly_dataset_sample = ConcatDataset([anomaly_dataset_sample_real])

        subset_size_sample_n = int(len(all_normal_dataset_sample) * args.gen_ratio)
        subset_size_sample_a = int(len(all_anomaly_dataset_sample) * args.gen_ratio)
        sampler_n = RandomSampler(all_normal_dataset_sample, replacement=False, num_samples=subset_size_sample_n)
        sampler_a = RandomSampler(all_anomaly_dataset_sample, replacement=False, num_samples=subset_size_sample_a)
        normal_loader_sample = DataLoader(all_normal_dataset_sample, batch_size=batch_size, sampler=sampler_n, drop_last=True, num_workers=4, pin_memory=True)
        anomaly_loader_sample = DataLoader(all_anomaly_dataset_sample, batch_size=batch_size, sampler=sampler_a, drop_last=True, num_workers=4, pin_memory=True)

    normal_dataset = UBDataset(args.visual_length, args.train_list, False, True)
    normal_loader = DataLoader(normal_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    anomaly_dataset = UBDataset(args.visual_length, args.train_list, False, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    test_dataset = UBDataset(args.visual_length, args.test_list, True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = ScoreNet(args.embed_dim, args.visual_length, args.visual_width, args.visual_head, 
                        args.visual_layers, args.attn_window, args.layer_ncsn, args.head_ncsn, 
                        args.num_sigmas, args.ldSample_lr, args.n_steps_each, device, 
                        args.margin, args.anneal_power, args.path_n,
                        args.r, args.lora_alpha, args.window_size_n, args.window_size_a)
    model.to(device)

    # Compute model complexity
    input_shape = (1, args.visual_length, args.visual_width)
    # calculate_model_complexity(model, input_shape, device, logger)

    if args.data_aug == True:
        train_with_aug(logger, model, normal_loader, normal_loader_sample, anomaly_loader, anomaly_loader_sample, test_loader, args, label_map, device)
    else:
        train(logger, model, normal_loader, anomaly_loader, test_loader, args, label_map, cls_list, device)

