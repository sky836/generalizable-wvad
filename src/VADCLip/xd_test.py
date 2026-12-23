import torch
import torch_npu

from torch import nn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ClipVad import CLIPVAD
from utils.dataset import XDDataset, XDDataset2
from utils.tools import get_batch_mask, get_prompt_text
from utils.xd_detectionMAP import getDetectionMAP as dmAP
import xd_option

def test(model, testdataloader, maxlen, prompt_text, gt, gtsegments, gtlabels, device):
    
    model.to(device)
    model.eval()

    element_logits2_stack = []

    pred_by_event = {}
    gt_by_event = {}
    gt_cursor = 0  # Current offset in the global ground truth

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0)
            length = item[2]
            # event_count = int(item[3])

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
            _, logits1, logits2, f = model(visual, padding_mask, prompt_text, lengths)
            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])
            prob2 = (1 - logits2[0:len_cur].softmax(dim=-1)[:, 0].squeeze(-1))
            prob1 = torch.sigmoid(logits1[0:len_cur].squeeze(-1))

            # Slice the global ground truth for the current video
            video_gt = gt[gt_cursor: gt_cursor + len_cur*16]
            gt_cursor += len_cur*16  # Advance the cursor

            # if event_count == 0 and len(np.unique(video_gt)) == 2:
            #     print(i) 

            prob1_repeat = np.repeat(prob1.detach().cpu().numpy(), 16)

            # Store the result in its group
            # if event_count not in pred_by_event:
            #     pred_by_event[event_count] = []
            #     gt_by_event[event_count] = []
            # pred_by_event[event_count].extend(prob1_repeat.tolist())
            # gt_by_event[event_count].extend(video_gt.tolist())  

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

    ROC1 = roc_auc_score(gt, np.repeat(ap1, 16))
    AP1 = average_precision_score(gt, np.repeat(ap1, 16))
    ROC2 = roc_auc_score(gt, np.repeat(ap2, 16))
    AP2 = average_precision_score(gt, np.repeat(ap2, 16))

    # np.save('test_results/XD/VadCLIP_84_78/pred.npy', np.repeat(ap2, 16))

    print("AUC1: ", ROC1, " AP1: ", AP1)
    print("AUC2: ", ROC2, " AP2:", AP2)

    # dmap, iou = dmAP(element_logits2_stack, gtsegments, gtlabels, excludeNormal=False)
    # averageMAP = 0
    # for i in range(5):
    #     print('mAP@{0:.1f} ={1:.2f}%'.format(iou[i], dmap[i]))
    #     averageMAP += dmap[i]
    # averageMAP = averageMAP/(i+1)
    # print('average MAP: {:.2f}'.format(averageMAP))

    # Compute metrics by event_count
    # for ec in sorted(pred_by_event.keys()):
    #     y_true = np.array(gt_by_event[ec])
    #     y_pred = np.array(pred_by_event[ec])
    #     if len(np.unique(y_true)) < 2:  # AUC is undefined for single-class videos
    #         continue
    #     ap = average_precision_score(y_true, y_pred)
    #     auc = roc_auc_score(y_true, y_pred)
    #     print(f"EventCount={ec}: AUC={auc:.4f}, AP={ap:.4f}")

    return ROC1, AP2 ,0#, averageMAP


if __name__ == '__main__':
    device = "npu:" if torch.npu.is_available() else "cpu"
    args = xd_option.parser.parse_args()

    label_map = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})

    test_dataset = XDDataset2(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(label_map)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)
    checkpoint_path = r'save_checkpoints/VadCLIP-XD_Violence-2025-10-29-19-43-08/checkpoint.pth'
    # checkpoint_path = 'save_checkpoints/VADClip-UCFCrime-2025-10-02-23-42-25/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)

    test(model, test_loader, args.visual_length, prompt_text, gt, gtsegments, gtlabels, device)