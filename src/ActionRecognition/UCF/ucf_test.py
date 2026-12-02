import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import logging
import random
import torch
import torch_npu

from torch import nn
import torch
import torch_npu.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from model import AR
from utils.dataset import UCFDataset
from utils.tools import get_batch_mask, get_prompt_text
from utils.ucf_detectionMAP import getDetectionMAP as dmAP
import ucf_option

def test(model, testdataloader, label2id, device, logger):
    
    model.to(device)
    model.eval()
    model.flag = 'Test'

    total = correct = 0

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].float().to(device)
            labels = item[1]  # B, 1

            int_labels = [label2id[label] for label in labels]
            int_labels = torch.tensor(int_labels, dtype=torch.long).to(device)

            if visual.dim() > 3:
                visual = visual.squeeze(0)

            logits = model(visual)  # B, N

            if visual.dim() > 3:
                logits = logits.mean(0).squeeze()

            if labels[0] != 'Normal':
                total += int_labels.shape[0]
                correct += (logits.topk(1)[1] == int_labels).sum().item()

    acc = correct / total
    
    logger.info("ACC: %.4f", acc)

    return acc


if __name__ == '__main__':
    device = "npu:" if torch.npu.is_available() else "cpu"
    args = ucf_option.parser.parse_args()

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys())}

    testdataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    model = AR(args.visual_width, args.visual_length, args.nums_cls, args.visual_layers, args.visual_head)
    model.to(device)

    checkpoint_path = r'save_checkpoints/UCF/MOME_UCF_bce_1attn_0_0002align_25e_7ba_0_01diff/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    test(model, testdataloader, label2id, device, logger)