import os
import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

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
from utils.dataset import UCFDataset
from utils.tools import get_batch_mask, get_prompt_text
from RTFM.model import rtfm
from PLOVAD.model import plovad
from utils.ucf_detectionMAP import getDetectionMAP as dmAP
import models.model_option as model_option

label_map_xd = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})
label_map_ucf = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
label_map_msad = dict({'Assault': 'assault', 'Explosion': 'explosion', 'Fighting': 'fighting', 'Fire': 'fire', 'Normal': 'normal', 'Object_falling': 'object_falling', 'People_falling': 'people_falling', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Traffic_accident': 'traffic_accident', 'Vandalism': 'vandalism', 'Water_incident': 'water_incident'})


def SaveTrainFrameScores(args, model, train_loader, maxlen, device, index):
    model.to(device)
    model.eval()
    model.flag = 'Test'

    all_paths = []
    all_labels = []
    all_scores = []
    all_frame_idx = []

    with torch.no_grad():
        for i, item in enumerate(train_loader):
            visual = item[0].squeeze(0).float().to(device)
            label = item[1][0]   # string
            path = item[3][0]    # The dataset must return the path for each sample
            length = int(item[2])

            length = int(length)
            if length < maxlen:
                visual = visual.unsqueeze(0)

            logits = model.forward_test(visual)
            logits = logits.reshape(-1, logits.shape[-1])
            prob = logits.squeeze(-1)[:length]   # frame-level score

            prob = prob.detach().cpu().numpy()

            f_indices = np.arange(length)
            paths_array = np.full(length, path)
            labels_array = np.full(length, label)
            scores_array = prob[:length]

            all_paths.extend(paths_array.tolist())
            all_labels.extend(labels_array.tolist())
            all_frame_idx.extend(f_indices.tolist())
            all_scores.extend(scores_array.tolist())

    # ===== Save results =====
    save_path = args.train_list + '_' + args.model_name + '_frame_score.csv'

    score_col = f'score_{index}'

    new_df = pd.DataFrame({
        'path': all_paths,
        'label': all_labels,
        'frame_index': all_frame_idx,
        score_col: all_scores
    })

    if index == 0 or not os.path.exists(save_path):
        # First write
        new_df.to_csv(save_path, index=False)
    else:
        # Read the existing file
        old_df = pd.read_csv(save_path)

        # Verify row alignment
        assert len(old_df) == len(new_df), "行数不一致，数据错位了！"

        # Add a new column
        old_df[score_col] = new_df[score_col]

        old_df.to_csv(save_path, index=False)

    print(f"Saved frame scores to {save_path} (column: {score_col})")


def Test_cls(args, model, testdataloader, maxlen, gt, device, logger):
    
    model.to(device)
    model.eval()

    element_logits2_stack = []

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0)
            length = item[2]
            # f_path = item[3]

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
            padding_mask = get_batch_mask(lengths, maxlen).to(device)
            logits1, logits2 = model.forward_test(visual, lengths)
            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])
            prob2 = (1 - logits2[0:len_cur].softmax(dim=-1)[:, 0].squeeze(-1))
            prob1 = torch.sigmoid(logits1[0:len_cur].squeeze(-1))

            if i == 0:
                ap1 = prob1
                ap2 = prob2
            else:
                ap1 = torch.cat([ap1, prob1], dim=0)
                ap2 = torch.cat([ap2, prob2], dim=0)

            element_logits2 = logits2[0:len_cur].softmax(dim=-1).detach().cpu().numpy()
            element_logits2 = np.repeat(element_logits2, 16, 0)
            element_logits2_stack.append(element_logits2)

    ap1 = ap1.cpu().numpy()
    ap2 = ap2.cpu().numpy()
    ap1 = ap1.tolist()
    ap2 = ap2.tolist()

    # save_dir = 'test_results/UCF/VadCLIP'
    # os.makedirs(save_dir, exist_ok=True)
    # np.save(os.path.join(save_dir, 'pred.npy'), np.repeat(ap1, 16))

    ROC1 = roc_auc_score(gt, np.repeat(ap1, args.clip_len))
    AP1 = average_precision_score(gt, np.repeat(ap1, args.clip_len))
    ROC2 = roc_auc_score(gt, np.repeat(ap2, args.clip_len))
    AP2 = average_precision_score(gt, np.repeat(ap2, args.clip_len))
    
    logger.info("AUC1: %.4f AP1: %.4f", ROC1, AP1)
    logger.info("AUC2: %.4f AP2: %.4f", ROC2, AP2)

    # dmap, iou = dmAP(element_logits2_stack, gtsegments, gtlabels, excludeNormal=False)
    # averageMAP = 0
    # for i in range(5):
    #     logger.info('mAP@{0:.1f} ={1:.2f}%'.format(iou[i], dmap[i]))
    #     averageMAP += dmap[i]
    # averageMAP = averageMAP/(i+1)
    # logger.info('average MAP: {:.2f}'.format(averageMAP))

    return ROC1, AP1

def Test(args, model, testdataloader, maxlen, gt, device, logger):
    
    model.to(device)
    model.eval()
    model.flag = 'Test'

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0).float()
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
            logits1 = model.forward_test(visual)

            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            prob1 = logits1[0:len_cur].squeeze(-1)

            if i == 0:
                ap1 = prob1
            else:
                ap1 = torch.cat([ap1, prob1], dim=0)

    ap1 = ap1.cpu().numpy()
    ap1 = ap1.tolist()

    ROC1 = roc_auc_score(gt, np.repeat(ap1, args.clip_len))
    AP1 = average_precision_score(gt, np.repeat(ap1, args.clip_len))

    # save_dir = 'test_results/SSM/UCF/plovad_ood3'
    # os.makedirs(save_dir, exist_ok=True)
    # np.save(os.path.join(save_dir, 'pred.npy'), np.repeat(ap1, args.clip_len))
    
    logger.info("AUC1: %.4f AP1: %.4f", ROC1, AP1)

    return ROC1, AP1


if __name__ == '__main__':
    device = "npu" if torch.npu.is_available() else "cpu"
    args = model_option.parser.parse_args()

    label_map = dict({'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson', 'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion', 'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery', 'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing', 'Vandalism': 'Vandalism'})

    testdataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(label_map)
    gt = np.load(args.gt_path)
    # gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    # gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    model = plovad(args)
    model.to(device)

    checkpoint_path = r'save_checkpoints/plovad-UCF-2026-04-07-11-39-02/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    Test(args, model, testdataloader, args.visual_length, gt, device, logger)