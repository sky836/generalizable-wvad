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
from URDMU import URDMU
import ucf_option
from utils.dataset import FadDataset

def test(model, testdataloader, gt, device, maxlen, logger):
    
    model.to(device)
    model.eval()
    model.flag = 'Test'

    element_logits2_stack = []

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].float().to(device).squeeze(0)
            length = item[2]
            length = int(length)

            if length < maxlen:
                visual = visual.unsqueeze(0)

            visual = visual.to(device)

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

        return ROC, AP


if __name__ == '__main__':
    device = "npu:" if torch.npu.is_available() else "cpu"
    args = ucf_option.parser.parse_args()

    label_map = dict({'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson', 'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion', 'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery', 'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing', 'Vandalism': 'Vandalism'})

    testdataset = FadDataset(args.visual_length, args.test_list, True)
    testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    gt = np.load(args.gt_path)

    model = URDMU(args.input_size, flag = "Train", a_nums = 60, n_nums = 60)
    model.to(device)

    checkpoint_path = r'save_checkpoints/MOME_bce_1r/checkpoint.pth'
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    test(model, testdataloader, args.visual_length, gt, device, logger)