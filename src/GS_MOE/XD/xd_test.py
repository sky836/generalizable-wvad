import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import logging
import torch
import torch_npu
# 
from torch import nn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from gsMOE import GSMOE
from utils.dataset import XDDataset, XDDataset2
from utils.tools import get_batch_mask, get_prompt_text
from utils.xd_detectionMAP import getDetectionMAP as dmAP
import pandas as pd
import xd_option

def test(model, testdataloader, maxlen, gt, device, logger):

    model.to(device)
    model.eval()
    model.flag = 'Test'

    pred_by_event = {}
    gt_by_event = {}
    video_count_by_event = {}
    gt_cursor = 0

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0)
            labels = item[1]
            length = item[2]
            event_count = int(item[3])

            length = int(length)
            if length < maxlen:
                visual = visual.unsqueeze(0)

            # int_anomaly_labels = [label2id[i] for i in labels]
            visual = visual.to(device)
            logits1, _ = model(visual)
            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            prob1 = logits1[0:length].squeeze(-1)

            # Slice the global ground truth for the current video
            video_gt = gt[gt_cursor: gt_cursor + length*16]
            gt_cursor += length*16  # Advance the cursor

            # if event_count == 0 and len(np.unique(video_gt)) == 2:
            #     print(i) 

            prob1_repeat = np.repeat(prob1.detach().cpu().numpy(), 16)
            if event_count not in pred_by_event:
                pred_by_event[event_count] = []
                gt_by_event[event_count] = []
                video_count_by_event[event_count] = 0

            pred_by_event[event_count].extend(prob1_repeat.tolist())
            gt_by_event[event_count].extend(video_gt.tolist())  
            video_count_by_event[event_count] += 1

            if i == 0:
                ap1 = prob1
            else:
                ap1 = torch.cat([ap1, prob1], dim=0)

    ap1 = ap1.cpu().numpy()
    ap1 = ap1.tolist()

    ROC1 = roc_auc_score(gt, np.repeat(ap1, 16))
    AP1 = average_precision_score(gt, np.repeat(ap1, 16))
    
    logger.info("AUC1: %.4f AP1: %.4f", ROC1, AP1)

    final_pred_by_event = {}
    final_gt_by_event = {}
    final_video_count = {}

    for ec in pred_by_event.keys():
        if ec >= 10:
            # Group counts of ten or more under "10+"
            target_key = "10+"
        else:
            target_key = ec
        
        if target_key not in final_pred_by_event:
            final_pred_by_event[target_key] = []
            final_gt_by_event[target_key] = []
            final_video_count[target_key] = 0
            
        final_pred_by_event[target_key].extend(pred_by_event[ec])
        final_gt_by_event[target_key].extend(gt_by_event[ec])
        final_video_count[target_key] += video_count_by_event[ec]

    sorted_keys = sorted([k for k in final_pred_by_event.keys() if isinstance(k, int)])
    if "10+" in final_pred_by_event:
        sorted_keys.append("10+")

    for ec in sorted_keys:
        y_true = np.array(final_gt_by_event[ec])
        y_pred = np.array(final_pred_by_event[ec])
        
        if len(np.unique(y_true)) < 2: 
            logger.info(f"EventCount={ec}: Skipping (Only one class present), Videos={final_video_count[ec]}")
            continue
            
        ap = average_precision_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred)
        logger.info(f"EventCount={ec}: AUC={auc:.4f}, AP={ap:.4f}, Videos={final_video_count[ec]}")

    return ROC1, AP1


if __name__ == '__main__':
    device = "npu" if torch.npu.is_available() else "cpu"
    args = xd_option.parser.parse_args()

    label_map = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})

    testdataset = XDDataset2(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    model = GSMOE(args, args.nums_exprts, args.visual_width, device)
    model.to(device)

    checkpoint_path = r'save_checkpoints/MOME-XD_Violence-2026-01-23-12-07-03/checkpoint.pth'
    # checkpoint_path = r'save_checkpoints/GSMOE-UCFCrime-2026-01-23-12-00-16/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    test(model, testdataloader, args.visual_length, gt, device, logger)