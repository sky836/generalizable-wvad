import os
import sys
import time
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)


import logging
import torch
import torch_npu

from torch import nn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from URDMU import URDMU
import ucf_option
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from utils.dataset import UCFDataset

def test(model, testdataloader, gt, device, maxlen):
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

        print(ROC)

        return ROC, AP

if __name__ == '__main__':
    device = "npu:" if torch.npu.is_available() else "cpu"
    args = ucf_option.parser.parse_args()
    
    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})
    testdataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)
    gt = np.load(args.gt_path)

    model = URDMU(args.input_size, flag = "Train", a_nums = 60, n_nums = 60)
    # checkpoint_path = r'model/checkpoint.pth/URDMU_UCF/checkpoint.pth'
    checkpoint_path = r'model/checkpoint.pth/URDMU_XD/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.to(device)
    begin_time = time.time()
    AUC, AP = test(model, testdataloader, gt, device, args.visual_length)
    print(time.time()-begin_time)