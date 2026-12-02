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
from utils.dataset import UCFDataset, XDDataset2, XDDataset_read
from utils.tools import get_batch_mask, get_prompt_text
from utils.ucf_detectionMAP import getDetectionMAP as dmAP
import SSM_OOD.XD.xd_option as xd_option

def test(model, testdataloader, maxlen, gt, device, logger):
    
    model.to(device)
    model.eval()
    model.flag = 'Test'

    preds = []
    gts = []
    gt_ptr = 0

    video_gt = []
    video_pred = []
    frames_pred = []

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0)
            label = item[1]
            length = item[2]
            # path = item[3]

            # actual_frames = length * 16
            # is_normal = (label[0] == 'A')
            # current_video_gt = gt[gt_ptr : gt_ptr + actual_frames]
            # gt_ptr += actual_frames
            # if not is_normal:
            #     continue
            # v_label = 0 if (label[0] == 'A') else 1
            # video_gt.append(v_label)

            length = int(length)
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)

            visual = visual.to(device)

            lengths = torch.zeros(int(length / maxlen) + 1).to(device)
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

            # preds.append(np.repeat(prob1.cpu().numpy(), 16))
            # gts.append(current_video_gt)

            # if prob1.mean()<0.01:
            #     # print(path, ':', prob1.mean())
            #     prob1[:]=0
            # v_score = video_score.mean().item()
            # video_pred.append(v_score)

            frames_pred.append(prob1)
    
    ap1 = torch.cat(frames_pred, dim=0).cpu().numpy()
    ROC1 = roc_auc_score(gt, np.repeat(ap1, 16))
    AP1 = average_precision_score(gt, np.repeat(ap1, 16))

    # np.save('test_results/XD/SSM/XD/B4/pred.npy', np.repeat(ap1, 16))

    fpr_list, tpr_list, _ = roc_curve(gt, np.repeat(ap1, 16))

    target_fprs = [0.001, 0.01, 0.05]
    tpr_at_fpr = []

    for target in target_fprs:
        res_tpr = np.interp(target, fpr_list, tpr_list)
        tpr_at_fpr.append(res_tpr)
    
    logger.info("AUC1: %.4f AP1: %.4f", ROC1, AP1)
    for i, target in enumerate(target_fprs):
        logger.info(f"TPR @ FPR={target*100:.2f}%: {tpr_at_fpr[i]:.4f}")
    
    # final_probs = np.concatenate(preds)
    # final_gts = np.concatenate(gts)
    # ROC1 = roc_auc_score(final_gts, final_probs)
    # AP1 = average_precision_score(final_gts, final_probs)
    # logger.info("AUC1: %.4f AP1: %.4f", ROC1, AP1)
    # np.save('gt_a.npy', final_gts)
    # np.save('pred_a.npy', final_probs)
    # video_pred = np.array(video_pred)
    # video_gt = np.array(video_gt)
    # ROC_video = roc_auc_score(video_gt, video_pred)
    # AP_video = average_precision_score(video_gt, video_pred)

    # fpr, tpr, _ = roc_curve(video_gt, video_pred)
    # tpratfpr = []
    # for target in target_fprs:
    #     res = np.interp(target, fpr, tpr)
    #     tpratfpr.append(res)
    # for i, target in enumerate(target_fprs):
    #     logger.info(f"video level: TPR @ FPR={target*100:.2f}%: {tpratfpr[i]:.4f}")

    # logger.info("--- Frame Level --- AUC: %.4f AP: %.4f", ROC1, AP1)
    # logger.info("--- Video Level --- AUC: %.4f AP: %.4f", ROC_video, AP_video)

    return ROC1, AP1


if __name__ == '__main__':
    device = "npu" if torch.npu.is_available() else "cpu"
    args = xd_option.parser.parse_args()

    label_map = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys() if k != 'A')}

    test_dataset = XDDataset2(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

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

    checkpoint_path = r'save_checkpoints/MOScore-XD-2026-03-06-11-22-37/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    test(model, testdataloader, args.visual_length, gt, device, logger)