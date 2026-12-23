import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

# os.environ['KMP_DUPLICATE_LIB_OK']='True'
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import datetime
import logging
import torch
import torch_npu

from torch import nn
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard.writer import SummaryWriter
import numpy as np
import random

from calflops import calculate_flops
from torchinfo import summary

from MOScoreNet import ncsn, ncsn_mlp, ncsn_trans
from SSM_OOD.pretrain_ncsn.test import test
from utils.dataset import UBDataset, UCFDataset, XDDataset, XDDataset2, XDDataset_read
from utils.tools import get_batch_mask, get_prompt_text, get_batch_label, myAD_loss, print_args
import SSM_OOD.pretrain_ncsn.option as option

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

def train(logger, model_normal, normal_loader, testdataloader, args, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-pretrain-XD-{now}")
    # log_path = os.path.join(args.log_path, f"{args.model_name}-UCFCrime-{now}.log")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-pretrain-XD-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)

    optimizer_normal = torch.optim.AdamW(model_normal.parameters(), lr=args.lr, weight_decay=args.wd, eps=1e-4)
    scheduler = MultiStepLR(optimizer_normal, args.scheduler_milestones, args.scheduler_rate)
    gt = np.load(args.gt_path_ub)
    auc_best = 0
    best_index = {'auc_best':0, 'epoch':-1, 'step':-1}

    sigmas = torch.from_numpy(np.exp(np.linspace(np.log(args.sigma_high), np.log(args.sigma_low), args.num_sigmas))).float().to(device)

    total_batches_normal = len(normal_loader)

    for e in range(args.max_epoch):
        model_normal.train()

        for i, item in enumerate(normal_loader):
            sigmas_idx = torch.randint(0, args.num_sigmas, size=(args.batch_size,), device=device)
            used_sigmas = sigmas[sigmas_idx].view(-1, 1, 1).to(device)

            f, label, lengths = item[0].to(device), item[1], item[2].to(device)
            perturbed_f = f + torch.randn_like(f).to(device) * used_sigmas
            target = - 1 / (used_sigmas ** 2) * (perturbed_f - f)
            grad = model_normal(perturbed_f, used_sigmas)
            loss_dsm = 1 / 2. * ((grad - target) ** 2).mean(dim=(1,2))  * used_sigmas[:,0,0] ** args.anneal_power

            optimizer_normal.zero_grad()
            loss = loss_dsm.mean(dim=0)
            loss.backward()
            # torch.nn.utils.clip_grad_value_(model_normal.parameters(), 0.5)  # Clip by Value
            # torch.nn.utils.clip_grad_norm_(model_normal.parameters(), 0.1)  # Clip by Norm
            optimizer_normal.step()

            if i % 5 == 0:
                grad_max = -float('inf')
                grad_min = float('inf')
                for p in model_normal.parameters():
                    if p.grad is not None:
                        grad_max = max(grad_max, p.grad.max().item())
                        grad_min = min(grad_min, p.grad.min().item())
                curr_lr = optimizer_normal.param_groups[0]['lr']
                logger.info('epoch: %d | step: %d | loss: %.4f | g_max: %.6f | g_min: %.6f | lr: %.6f', 
                            e + 1, i, loss.item(), grad_max, grad_min, curr_lr)
                
                global_step = e * total_batches_normal + i
                log_sigma_loss(loss_dsm, used_sigmas, "Normal", logger, i, writer, global_step)
                
                writer.add_scalar(scalar_value=loss.item(), global_step=global_step, tag='Normal/Loss')
                writer.add_scalar('Normal/Grad_Max', grad_max, global_step)
                writer.add_scalar('Normal/Grad_Min', grad_min, global_step)

                checkpoint = {'model_state_dict': model_normal.state_dict()}
                torch.save(checkpoint, checkpoint_path + f'/checkpoint.pth')
        
        AUC, AP = test(model_normal, testdataloader, args.visual_length, gt, args.num_sigmas, device, logger, args)

        if AUC > auc_best:
            auc_best = AUC 
            best_index['auc_best'] = auc_best
            best_index['epoch'] = e
            best_index['step'] = i
            checkpoint = {'model_state_dict': model_normal.state_dict()}
            torch.save(checkpoint, checkpoint_path + f'/checkpoint_{auc_best:.2f}.pth')
            logger.info('save with auc: %.4f', best_index["auc_best"])

        scheduler.step()  

    logger.info('best auc: %.4f, epoch: %d, step: %d', best_index["auc_best"], best_index["epoch"], best_index["step"])

def setup_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    torch.npu.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def calculate_model_complexity(model, input_shape, device, logger):
    logger.info("=" * 60)
    logger.info("模型结构分析")
    logger.info("=" * 60)

    # Create dummy inputs
    batch_size, seq_len, feat_dim = input_shape
    dummy_visual = torch.randn(batch_size, seq_len, feat_dim).to(device)
    dummy_lengths = torch.tensor([seq_len] * batch_size, dtype=torch.long).to(device)
    dummy_y = torch.tensor([0.01] * batch_size).to(device)  

    # Wrap the model for torchinfo and calflops to avoid string inputs
    class WrappedModel(nn.Module):
        def __init__(self, model, lengths, dummy_y):
            super().__init__()
            self.model = model
            self.dummy_y = dummy_y
            self.lengths = lengths

        def forward(self, visual):
            return self.model(visual, self.dummy_y)

    wrapped_model = WrappedModel(model, dummy_lengths, dummy_y)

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

        _ = model(dummy_visual, dummy_y)

        if torch.npu.is_available():
            max_memory = torch.npu.max_memory_allocated() / 1024 / 1024  # MB
            logger.info(f"GPU 显存峰值使用: {max_memory:.2f} MB")

    logger.info("=" * 60)

    return total_params, trainable_params, flops, macs, flops_params, max_memory

if __name__ == '__main__':
    args = option.parser.parse_args()
    device = "npu:{0}".format(args.device) if torch.npu.is_available() else "cpu"
    setup_seed(args.seed)

    checkpoint_dir = os.path.dirname(args.checkpoint_path)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.StreamHandler()])
    logger = logging.getLogger(__name__)
    print_args(args, logger)

    # label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    # label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys() if k != 'Normal')}

    label_map = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys() if k != 'A')}

    # normal_dataset_ucf = UCFDataset(args.visual_length, args.train_list_ucf, False, label_map, True)
    # normal_loader_ucf = DataLoader(normal_dataset_ucf, batch_size=args.batch_size, shuffle=True, drop_last=True)
    # anomaly_dataset_ucf = UCFDataset(args.visual_length, args.train_list_ucf, False, label_map, False)
    # anomaly_loader_ucf = DataLoader(anomaly_dataset_ucf, batch_size=args.batch_size, shuffle=True, drop_last=True)

    # normal_dataset_xd = XDDataset_read(args.visual_length, args.train_list_xd, False, label_map, True)
    # normal_loader_xd = DataLoader(normal_dataset_xd, batch_size=args.batch_size, shuffle=True, drop_last=True)
    # anomaly_dataset_xd = XDDataset_read(args.visual_length, args.train_list_xd, False, label_map, False)
    # anomaly_loader_xd = DataLoader(anomaly_dataset_xd, batch_size=args.batch_size, shuffle=True, drop_last=True)

    normal_dataset_ub = UBDataset(args.visual_length, args.train_list_ub, False, True)
    # normal_loader_ub = DataLoader(normal_dataset_ub, batch_size=args.batch_size, shuffle=True, drop_last=True)
    # anomaly_dataset_ub = UBDataset(args.visual_length, args.train_list_ub, False, label_map, False)
    # anomaly_loader_ub = DataLoader(anomaly_dataset_ub, batch_size=args.batch_size, shuffle=True, drop_last=True)

    test_dataset = UBDataset(args.visual_length, args.test_list_ub, True)
    testdataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    all_normal_datasets = [normal_dataset_ub]

    normal_dataset = ConcatDataset(all_normal_datasets)

    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model_normal = ncsn_trans(args.visual_width, args.visual_length, args.layer_ncsn, args.head_ncsn, args.num_sigmas, device)
    model_normal.to(device)

    # Compute model complexity
    input_shape = (1, args.visual_length, args.visual_width)
    calculate_model_complexity(model_normal, input_shape, device, logger)

    train(logger, model_normal, normal_loader, testdataloader, args, device)