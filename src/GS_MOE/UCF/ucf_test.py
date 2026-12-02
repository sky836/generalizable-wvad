import os
import sys
import time

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import logging
import random
import torch
import torch_npu

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from gsMOE import GSMOE

from utils.dataset import UCFDataset
import pandas as pd
import ucf_option

def test(model, testdataloader, maxlen, gt, label2id, device, logger):
    model.to(device)
    model.eval()
    model.flag = 'Test'

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0)
            labels = item[1]
            length = item[2]

            length = int(length)
            if length < maxlen:
                visual = visual.unsqueeze(0)

            # int_anomaly_labels = [label2id[i] for i in labels]
            visual = visual.to(device)
            logits1, _ = model(visual)
            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            prob1 = logits1[0:length].squeeze(-1)

            if i == 0:
                ap1 = prob1
            else:
                ap1 = torch.cat([ap1, prob1], dim=0)
    
    ap1 = ap1.cpu().numpy()
    ap1 = ap1.tolist()

    ROC1 = roc_auc_score(gt, np.repeat(ap1, 16))
    AP1 = average_precision_score(gt, np.repeat(ap1, 16))
    
    logger.info("AUC1: %.4f AP1: %.4f", ROC1, AP1)

    return ROC1, AP1


if __name__ == '__main__':
    device = "npu" if torch.npu.is_available() else "cpu"
    args = ucf_option.parser.parse_args()

    label_map = dict({'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys())}

    testdataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    model = GSMOE(args, args.nums_exprts, args.visual_width, device)
    model.to(device)

    # checkpoint_path = r'save_checkpoints/GSMOE-UCFCrime-2026-01-23-12-00-16/checkpoint.pth'
    checkpoint_path = r'save_checkpoints/MOME-XD_Violence-2026-01-23-12-07-03/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    begin_time = time.time()
    test(model, testdataloader, args.visual_length, gt, label2id, device, logger)
    print(time.time()-begin_time)