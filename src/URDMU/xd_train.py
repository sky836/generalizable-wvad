import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import datetime
import logging
import torch
import torch_npu

from torch import nn
import torch
import torch_npu.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import numpy as np
import random

from URDMU import URDMU
from xd_test import test
from utils.dataset import XDDataset, XDDataset2
from utils.tools import AD_Loss, get_prompt_text, get_batch_label
import xd_option
from torch.utils.tensorboard import SummaryWriter

def train(model, normal_loader, anomaly_loader, testloader, args, label_map, device):
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    checkpoint_path = os.path.join(args.checkpoint_path, f"{args.model_name}-XD-{now}")
    # log_path = os.path.join(args.log_path, f"{args.model_name}-XD-{now}.log")
    tensorboard_path = os.path.join(args.tensorboard_path, f"{args.model_name}-XD-{now}/")
    if tensorboard_path:
        os.makedirs(tensorboard_path, exist_ok=True)
    if checkpoint_path:
        os.makedirs(checkpoint_path, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_path)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.StreamHandler()])
    logger = logging.getLogger(__name__)

    model.to(device)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    criterion = AD_Loss()
    prompt_text = get_prompt_text(label_map)
    ap_best = 0
    epoch = 0

    global_step = 0
    for e in range(args.max_epoch):
        model.train()
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            model.flag = 'Train'
            global_step += 1
            normal_features, normal_label, normal_lengths = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths = next(anomaly_iter)

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            text_labels = list(normal_label) + list(anomaly_label)
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)
            text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            labels = 1 - text_labels[:, 0].reshape(text_labels.shape[0])
            labels = labels.to(device)

            predict = model(visual_features)
            cost, loss = criterion(predict, labels)

            optimizer.zero_grad()
            cost.backward()
            optimizer.step()
            
            if global_step % 10 == 0:
                logger.info('epoch: %d | step: %d | cost: %.4f', e + 1, global_step, cost.item())
                AUC, AP = test(model, testloader, gt, device, args.visual_length, logger)
                logger.info('AUC: %.4f | AP: %.4f', AUC, AP)
                
                writer.add_scalar(scalar_value=cost.item(), global_step=global_step, tag='train/cost')
                writer.add_scalar(scalar_value=AUC, global_step=global_step, tag='test/AUC1')
                writer.add_scalar(scalar_value=AP, global_step=global_step, tag='test/AP1')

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

        checkpoint = torch.load(checkpoint_path + '/checkpoint.pth')
        model.load_state_dict(checkpoint['model_state_dict'])

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    torch.npu.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    args = xd_option.parser.parse_args()
    device = "cuda:{0}".format(args.device) if torch.npu.is_available() else "cpu"
    setup_seed(args.seed)

    label_map = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})

    normal_dataset = XDDataset2(args.visual_length, args.train_list, False, label_map, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True)

    anomaly_dataset = XDDataset2(args.visual_length, args.train_list, False, label_map, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True)

    test_dataset = XDDataset2(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = URDMU(args.input_size, flag = "Train", a_nums = 60, n_nums = 60)
    train(model, normal_loader, anomaly_loader, test_loader, args, label_map, device)