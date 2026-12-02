import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import torch
import torch_npu

from torch import nn
import torch
import torch_npu.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from URDMU import URDMU
from utils.dataset import XDDataset2
import xd_option

def test(model, testdataloader, gt, device, maxlen, logger):
    model.eval()

    with torch.no_grad():
        model.eval()
        model.flag = "Test"
        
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

        ROC = roc_auc_score(gt, np.repeat(ap, 16))
        AP = average_precision_score(gt, np.repeat(ap, 16))

        logger.info("AUC1: %.4f AP1: %.4f", ROC, AP)

        return ROC, AP

if __name__ == '__main__':
    device = "npu:" if torch.npu.is_available() else "cpu"
    args = xd_option.parser.parse_args()
    
    label_map = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})
    test_dataset = XDDataset2(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    gt = np.load(args.gt_path)

    model = URDMU(args.input_size, flag = "Train", a_nums = 60, n_nums = 60)
    # checkpoint_path = r'model/checkpoint.pth/URDMU_XD/checkpoint.pth'
    checkpoint_path = r'model/checkpoint.pth/URDMU-UCFCrime-2025-10-27-18-19-37/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.to(device)
    AUC, AP = test(model, test_loader, gt, device, args.visual_length)