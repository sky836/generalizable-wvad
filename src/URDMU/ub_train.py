import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

os.environ["ASCEND_LAUNCH_BLOCKING"] = "1"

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
import torch_npu.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.tensorboard.writer import SummaryWriter
import numpy as np
import random


from calflops import calculate_flops
from torchinfo import summary


from URDMU import URDMU
from ub_test import test
from utils.dataset import UBDataset, UCFDataset
from utils.tools import AD_Loss, get_batch_mask, get_prompt_text, get_batch_label, myAD_loss, print_args
import ub_option

def train(logger, model, normal_loader, anomaly_loader, val_loader, testloader, args, label_map, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-UBNormal-{now}")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-UBNormal-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)

    # model.to(device)
    gt_test = np.load(args.gt_test_path)
    gt_val = np.load(args.gt_val_path)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    criterion = AD_Loss()
    prompt_text = get_prompt_text(label_map)
    ap_best = 0
    best_index = {'ap_best':0, 'epoch':-1, 'step':-1}
    epoch = 0

    if args.use_checkpoint == True:
        checkpoint = torch.load(args.checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        ap_best = checkpoint['ap']
        logger.info("checkpoint info:")
        logger.info("epoch:", epoch+1, " ap:", ap_best)

    global_step = 0
    for e in range(args.max_epoch):
        model.train()
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            global_step += 1
            normal_features, normal_label, normal_lengths, frame_label_N = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths, frame_label_A = next(anomaly_iter)

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            text_labels = list(normal_label) + list(anomaly_label)
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)
            text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            labels = 1 - text_labels[:, 0].reshape(text_labels.shape[0])
            labels = labels.to(device)

            model.flag = 'Train'
            predict = model(visual_features.float()) 
            cost, loss = criterion(predict, labels)
            optimizer.zero_grad()
            cost.backward()
            optimizer.step()
                
            step = i * normal_loader.batch_size * 2
            if step % 128 == 0 and step != 0:
                logger.info('epoch: %d | step: %d | cost: %.4f', e + 1, global_step, cost.item())
                AUC_val, AP_val = test(model, val_loader, args.visual_length, gt_val, device, logger)
                AUC_test, AP_test = test(model, testloader, args.visual_length, gt_test, device, logger)
                
                writer.add_scalar(scalar_value=cost.item(), global_step=global_step, tag='train/cost')
                writer.add_scalar(scalar_value=AUC_val, global_step=global_step, tag='val/AUC1')
                writer.add_scalar(scalar_value=AP_val, global_step=global_step, tag='val/AP1')
                writer.add_scalar(scalar_value=AUC_test, global_step=global_step, tag='test/AUC1')
                writer.add_scalar(scalar_value=AP_test, global_step=global_step, tag='test/AP1')

                AP = AUC_val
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
            return self.model(visual)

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

        _ = model(dummy_visual)

        if torch.npu.is_available():
            max_memory = torch.npu.max_memory_allocated() / 1024 / 1024  # MB
            logger.info(f"GPU 显存峰值使用: {max_memory:.2f} MB")

    logger.info("=" * 60)

    return total_params, trainable_params, flops, macs, flops_params, max_memory



if __name__ == '__main__':
    args = ub_option.parser.parse_args()
    device = "cuda:{0}".format(args.device) if torch.npu.is_available() else "cpu"
    # seed = random.randint(0, 1e4)
    seed = args.seed
    setup_seed(seed)

    checkpoint_dir = os.path.dirname(args.checkpoint_path)
    # if checkpoint_dir:
    #     os.makedirs(checkpoint_dir, exist_ok=True)
    # if args.log_path:
    #     os.makedirs(args.log_path, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.StreamHandler()])
    logger = logging.getLogger(__name__)
    logger.info("seed: %s", seed)
    print_args(args, logger)

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys() if k != 'Normal')}
    
    normal_dataset = UBDataset(args.visual_length, args.train_list, False, label_map, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    anomaly_dataset = UBDataset(args.visual_length, args.train_list, False, label_map, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    val_dataset = UBDataset(args.visual_length, args.val_list, True, label_map)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    test_dataset = UBDataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = URDMU(args.visual_width, flag = "Train", a_nums = 60, n_nums = 60)

    model.to(device)

    # Compute model complexity
    input_shape = (1, args.visual_length, args.visual_width)
    calculate_model_complexity(model, input_shape, device, logger)

    train(logger, model, normal_loader, anomaly_loader, val_loader, test_loader, args, label_map, device)