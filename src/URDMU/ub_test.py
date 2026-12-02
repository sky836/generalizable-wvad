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
import torch_npu.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from URDMU import URDMU

from utils.dataset import UBDataset, UCFDataset
from utils.tools import get_batch_mask, get_prompt_text
from utils.ucf_detectionMAP import getDetectionMAP as dmAP
import pandas as pd
import ub_option

def test(model, testdataloader, maxlen, gt, device, logger):
    
    model.to(device)
    model.eval()
    model.flag = 'Test'

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].float().to(device).squeeze(0)
            length = item[2]
            length = int(length)

            if length < maxlen:
                visual = visual.unsqueeze(0)
            
            res = model(visual)
            a_predict = res["frame"]
            a_predict = a_predict.reshape(a_predict.shape[0]*a_predict.shape[1])

            prob = a_predict[0:length]

            if i == 0:
                ap = prob
            else:
                ap = torch.cat([ap, prob], dim=0)

    ap = ap.cpu().numpy()
    ap = ap.tolist()

    ROC = roc_auc_score(gt, np.repeat(ap, 1))
    AP = average_precision_score(gt, np.repeat(ap, 1))
    
    
    logger.info("AUC1: %.4f AP1: %.4f", ROC, AP)

    return ROC, AP


if __name__ == '__main__':
    device = "npu:" if torch.npu.is_available() else "cpu"
    args = ub_option.parser.parse_args()

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys() if k != 'Normal')}
    label2id['Normal'] = -1

    label2class_id = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 6:6, 7:7, 8:8, 9:9, 10:10, 11:11, 12:12}

    testdataset = UBDataset(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(label_map)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    model = URDMU(args.input_size, flag = "Train", a_nums = 60, n_nums = 60)
    model.to(device)

    checkpoint_path = r'save_checkpoints/MOME-UCFCrime-2025-09-28-17-15-57/checkpoint.pth'
    # checkpoint_path = r'save_checkpoints/MOME-XD_Violence-2025-10-12-16-01-22/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    
    begin_time = time.time()
    test(model, testdataloader, args.visual_length, gt, label2id, device, logger)
    print(time.time()-begin_time)