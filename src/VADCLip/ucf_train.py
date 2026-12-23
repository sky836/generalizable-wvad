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
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import random

from torchinfo import summary

from ClipVad import CLIPVAD
from ucf_test import test
from utils.dataset import UCFDataset
from utils.tools import get_batch_mask, get_prompt_text, get_batch_label, print_args
from calflops import calculate_flops
import ucf_option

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
    lengths = lengths.to(int)
    padding_mask = get_batch_mask(lengths, maxlen).to(device)
    
    return padding_mask

def train(logger, model, normal_loader, anomaly_loader, testloader, args, label_map, label2id, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-UCFCrime-{now}")
    # log_path = os.path.join(args.log_path, f"{args.model_name}-UCFCrime-{now}.log")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-UCFCrime-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)

    model.to(device)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    ap_best = 0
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
        loss_total1 = 0
        loss_total2 = 0
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            global_step += 1
            normal_features, normal_label, normal_lengths = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths = next(anomaly_iter)

            int_anomaly_labels = [label2id[label] for label in anomaly_label]

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            text_labels = list(normal_label) + list(anomaly_label)
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)
            text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            # padding_mask = get_padding_mask(feat_lengths, args.visual_length, device)

            text_features, logits1, logits2, _ = model(visual_features, None, prompt_text, feat_lengths) 
            #loss1
            loss1 = CLAS2(logits1, text_labels, feat_lengths, device)  # Binary anomaly detection loss
            loss_total1 += loss1.item()
            #loss2
            loss2 = CLASM(logits2, text_labels, feat_lengths, device)  # Multiclass classification loss
            loss_total2 += loss2.item()
            #loss3
            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)
            loss3 = loss3 / 13 * 1e-1  # Contrastive loss separates normal and anomalous text features

            loss = loss1 + loss2 + loss3
            # loss = loss1

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step = i * normal_loader.batch_size * 2
            if step % 1280 == 0 and step != 0:
            # if global_step % 10 == 0:
                logger.info('epoch: %d | step: %d | loss1: %.4f | loss2: %.4f | loss3: %.4f', 
                            e + 1, step, loss_total1 / (i + 1), loss_total2 / (i + 1), loss3.item())
                AUC, AP, AUC2, AP2, averageMAP = test(model, testloader, args.visual_length, prompt_text, gt, gtsegments, gtlabels, device, logger)
                
                writer.add_scalar(scalar_value=loss_total1 / (i+1), global_step=global_step, tag='train/Loss1')
                writer.add_scalar(scalar_value=loss_total2 / (i+1), global_step=global_step, tag='train/Loss2')
                writer.add_scalar(scalar_value=loss3.item(), global_step=global_step, tag='train/Loss3')
                writer.add_scalar(scalar_value=AUC, global_step=global_step, tag='test/AUC1')
                writer.add_scalar(scalar_value=AP, global_step=global_step, tag='test/AP1')
                writer.add_scalar(scalar_value=averageMAP, global_step=global_step, tag='test/averageMAP')

                AP = AUC
                if AP > ap_best:
                    ap_best = AP 
                    checkpoint = {
                        'epoch': e,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'ap': ap_best}
                    torch.save(checkpoint, checkpoint_path + '/checkpoint.pth')
                
        scheduler.step()        

        # torch.save(model.state_dict(), 'save_models/model_cur.pth')
        checkpoint = torch.load(checkpoint_path + '/checkpoint.pth')
        model.load_state_dict(checkpoint['model_state_dict'])  # Why replace the current weights with the best checkpoint so far?

    # checkpoint = torch.load(checkpoint_path)
    # torch.save(checkpoint['model_state_dict'], args.model_path)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    torch.npu.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
    logger.info("=" * 60)
    logger.info("模型结构分析")
    logger.info("=" * 60)

    # Create dummy inputs
    batch_size, seq_len, feat_dim = input_shape
    dummy_visual = torch.randn(batch_size, seq_len, feat_dim).to(device)
    dummy_lengths = torch.tensor([seq_len] * batch_size, dtype=torch.long).to(device)
    padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool).to(device)
    dummy_text = ["normal"] * batch_size  # Fixed text

    # Wrap the model for torchinfo and calflops to avoid string inputs
    class WrappedModel(nn.Module):
        def __init__(self, model, padding_mask, text_input, lengths):
            super().__init__()
            self.model = model
            self.text_input = text_input
            self.lengths = lengths
            self.padding_mask = padding_mask

        def forward(self, visual):
            return self.model(visual, self.padding_mask, self.text_input, self.lengths)[1]

    wrapped_model = WrappedModel(model, padding_mask, dummy_text, dummy_lengths)

    # Print the model architecture
    # logger.info("Model architecture:")
    # summary_str = summary(
    #     wrapped_model,
    #     input_size=(batch_size, seq_len, feat_dim),
    #     verbose=2,
    #     depth=2,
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
    flops, macs, flops_params = calculate_flops(wrapped_model, input_shape)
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

        _ = model(dummy_visual, padding_mask, dummy_text, dummy_lengths)

        if torch.npu.is_available():
            max_memory = torch.npu.max_memory_allocated() / 1024 / 1024  # MB
            logger.info(f"GPU 显存峰值使用: {max_memory:.2f} MB")

    logger.info("=" * 60)

    return total_params, trainable_params, flops, macs, flops_params, max_memory

if __name__ == '__main__':
    args = ucf_option.parser.parse_args()
    device = "npu:{0}".format(args.device) if torch.npu.is_available() else "cpu"
    setup_seed(args.seed)

    checkpoint_dir = os.path.dirname(args.checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    if args.log_path:
        os.makedirs(args.log_path, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.StreamHandler()])
    logger = logging.getLogger(__name__)
    print_args(args, logger)

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys() if k != 'Normal')}

    normal_dataset = UCFDataset(args.visual_length, args.train_list, False, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    anomaly_dataset = UCFDataset(args.visual_length, args.train_list, False, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    test_dataset = UCFDataset(args.visual_length, args.test_list, True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)
    model.to(device)

    input_shape = (1, args.visual_length, args.visual_width)
    calculate_model_complexity(model, input_shape, device, logger)
    
    train(logger, model, normal_loader, anomaly_loader, test_loader, args, label_map, label2id, device)