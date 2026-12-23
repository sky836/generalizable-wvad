import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import logging
import random
import torch
# 
from torch import nn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from MOScoreNet import ScoreNet
from utils.dataset import UCFDataset
from utils.tools import get_batch_mask, get_prompt_text
from utils.ucf_detectionMAP import getDetectionMAP as dmAP
import ucf_option

def test(model, testdataloader, maxlen, gt, device, logger):
    
    model.to(device)
    model.eval()
    model.flag = 'Test'

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0)
            label = item[1]
            length = item[2]

            length = int(length)
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)

            visual = visual.to(device)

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
            logits1 = model(visual, lengths)

            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            prob1 = logits1[0:len_cur].squeeze(-1)

            if i == 0:
                ap1 = prob1
            else:
                ap1 = torch.cat([ap1, prob1], dim=0)

    ap1 = ap1.cpu().numpy()
    ap1 = ap1.tolist()

    window_size = 1
    pred_smooth = np.convolve(np.repeat(ap1, 16), np.ones(window_size) / window_size, mode='same')

    ROC1 = roc_auc_score(gt, np.repeat(ap1, 16))
    AP1 = average_precision_score(gt, np.repeat(ap1, 16))

    # save_dir = 'test_results/SSM/UCF/88_32'
    # os.makedirs(save_dir, exist_ok=True)
    # np.save(os.path.join(save_dir, 'pred.npy'), np.repeat(ap1, 16))

    # 3. Compute TPR at fixed FPR values
    # Get the FPR and TPR values along the ROC curve
    fpr_list, tpr_list, _ = roc_curve(gt, np.repeat(ap1, 16))

    # Specify target false positive rates, e.g., 0.1%, 1%, and 5%
    target_fprs = [0.001, 0.01, 0.05]
    tpr_at_fpr = []

    for target in target_fprs:
        # Look up the TPR near the target FPR
        # Use linear interpolation for greater precision than nearest-neighbor lookup
        res_tpr = np.interp(target, fpr_list, tpr_list)
        tpr_at_fpr.append(res_tpr)
    
    logger.info("AUC1: %.4f AP1: %.4f", ROC1, AP1)
    for i, target in enumerate(target_fprs):
        logger.info(f"TPR @ FPR={target*100:.2f}%: {tpr_at_fpr[i]:.4f}")

    return ROC1, AP1


if __name__ == '__main__':
    device = "npu" if torch.npu.is_available() else "cpu"
    args = ucf_option.parser.parse_args()

    label_map = dict({'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson', 'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion', 'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery', 'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing', 'Vandalism': 'Vandalism'})

    testdataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(label_map)
    gt = np.load(args.gt_path)
    # gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    # gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    model = ScoreNet(args.embed_dim, args.visual_length, args.visual_width, args.visual_head, 
                        args.visual_layers, args.attn_window, args.layer_ncsn, args.head_ncsn, 
                        args.num_sigmas, args.ldSample_lr, args.n_steps_each, device, 
                        args.sigma_high, args.sigma_low, args.anneal_power, args.path_n,
                        args.r, args.lora_alpha, args.window_size_n, args.window_size_a)
    model.to(device)

    checkpoint_path = r'save_checkpoints/MOScore-UCFCrime-2026-04-06-18-57-35/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    test(model, testdataloader, args.visual_length, gt, device, logger)