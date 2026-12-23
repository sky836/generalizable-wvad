import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

# print("Current file:", __file__)
# print("Project root:", project_root)
# print("sys.path:", sys.path)

import datetime
import logging
import os
import torch
import torch_npu
from torch import nn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard.writer import SummaryWriter
import numpy as np
import random


from calflops import calculate_flops
from torchinfo import summary

from gsMOE import GSMOE
from ucf_test import test
from utils.dataset import UCFDataset
from utils.tools import print_args
import ucf_option


def train(logger, model, normal_loader, anomaly_loader, testloader, args, label2id, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-UCFCrime-{now}")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-UCFCrime-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)

    gt = np.load(args.gt_path)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    ap_best = 0
    best_index = {'ap_best':0, 'epoch':-1, 'step':-1}
    epoch = 0

    global_step = 0
    for e in range(args.max_epoch):
        model.train()
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            global_step += 1
            normal_features, normal_label, normal_lengths = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths = next(anomaly_iter)

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            text_labels = list(anomaly_label)
            int_anomaly_labels = [label2id[i] for i in text_labels]
            gate_scores, out = model(visual_features) 
            loss_gate, loss_gate_st, loss_experts, loss_experts_st = model.forward_loss(out, gate_scores, int_anomaly_labels)

            if global_step > 15 :
                gate_scores = gate_scores.squeeze(-1)
                B, T = gate_scores.shape
                bce = nn.BCELoss()
                scores_A = gate_scores[B//2:]
                scores_N = gate_scores[:B//2]
                k = T//16 + 1
                topk_N = torch.topk(scores_N, k, dim=-1)[0].mean(-1)
                loss_N = bce(topk_N, torch.zeros_like(topk_N).to(topk_N.device))
                topk_A = torch.topk(scores_A, k, dim=-1)[0].mean(-1)
                loss_A = bce(topk_A, torch.ones_like(topk_A).to(topk_A.device))
                loss_gate = loss_N.mean() + loss_A.mean()

                loss = loss_gate + 1e-5*loss_gate_st + 1e-5*loss_experts + 1e-5*loss_experts_st 
            else:
                gate_scores = gate_scores.squeeze(-1)
                B, T = gate_scores.shape
                bce = nn.BCELoss()
                scores_A = gate_scores[B//2:]
                scores_N = gate_scores[:B//2]
                k = T//16 + 1
                topk_N = torch.topk(scores_N, k, dim=-1)[0].mean(-1)
                loss_N = bce(topk_N, torch.zeros_like(topk_N).to(topk_N.device))
                loss = loss_N.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
                
            step = i * normal_loader.batch_size * 2
            if step % 1280 == 0 and step != 0:
                logger.info('epoch: %d | step: %d | loss: %.4f | loss_gate: %.4f | loss_gate_st: %.4f | loss_experts: %.4f | loss_experts_st: %.4f',
                            e + 1, step, loss.item(), loss_gate.item(), loss_gate_st.item(), loss_experts.item(), loss_experts_st.item())
                AUC, AP = test(model, testloader, args.visual_length, gt, label2id, device, logger)

                AP = AUC
                if AP > ap_best:
                    ap_best = AP 
                    best_index['ap_best'] = ap_best
                    best_index['epoch'] = e
                    best_index['step'] = step
                    checkpoint = {
                        'epoch': e,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'ap': ap_best}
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
    os.environ["NPU_GLOBAL_SEED"] = str(seed)
    torch.use_deterministic_algorithms(True)


def calculate_model_complexity(model, input_shape, device, logger):
    logger.info("=" * 60)
    logger.info("模型结构分析")
    logger.info("=" * 60)

    # Create dummy inputs
    batch_size, seq_len, feat_dim = input_shape
    dummy_visual = torch.randn(batch_size, seq_len, feat_dim).to(device)
    dummy_text =  torch.zeros(batch_size//2).to(device)  # Fixed text

    # Wrap the model for torchinfo and calflops to avoid string inputs
    class WrappedModel(nn.Module):
        def __init__(self, model, text_input, dummy_visual):
            super().__init__()
            self.model = model
            self.text_input = text_input
            self.dummy_visual = dummy_visual

        def forward(self, x):
            return self.model(self.dummy_visual)

    wrapped_model = WrappedModel(model, dummy_text, dummy_visual)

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

        _ = model(dummy_visual)

        if torch.npu.is_available():
            max_memory = torch.npu.max_memory_allocated() / 1024 / 1024  # MB
            logger.info(f"GPU 显存峰值使用: {max_memory:.2f} MB")

    logger.info("=" * 60)

    return total_params, trainable_params, flops, macs, flops_params, max_memory

if __name__ == '__main__':
    args = ucf_option.parser.parse_args()
    device = "npu:{0}".format(args.device) if torch.npu.is_available() else "cpu"
    setup_seed(args.seed)
    AnomalyTextFeat = torch.load('list/Anomaly_text_features.pt', map_location=device)

    checkpoint_dir = os.path.dirname(args.checkpoint_path)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.StreamHandler()])
    logger = logging.getLogger(__name__)
    print_args(args, logger)

    label_map = dict({'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys())}
    
    normal_dataset = UCFDataset(args.visual_length, args.train_list, False, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    anomaly_dataset = UCFDataset(args.visual_length, args.train_list, False, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    test_dataset = UCFDataset(args.visual_length, args.test_list, True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = GSMOE(args, args.nums_exprts, args.visual_width, device)
    model.to(device)

    # Compute model complexity
    input_shape = (1, args.visual_length, args.visual_width)
    calculate_model_complexity(model, input_shape, device, logger)

    train(logger, model, normal_loader, anomaly_loader, test_loader, args, label2id, device)