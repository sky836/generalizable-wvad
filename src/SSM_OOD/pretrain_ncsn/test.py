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
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from MOScoreNet import LoRALinear, ScoreNet, ncsn_trans
from utils.dataset import UBDataset, UCFDataset, XDDataset_read
from utils.tools import get_batch_mask, get_prompt_text
from utils.ucf_detectionMAP import getDetectionMAP as dmAP
import SSM_OOD.pretrain_ncsn.option as option

def calculate_psnr(img1, img2):
    """Compute the PSNR between two tensors."""
    mse_per_frame = torch.mean((img1 - img2) ** 2, dim=-1)
    L = img2.max()
    psnr_tensor = 20 * torch.log10(L / torch.sqrt(mse_per_frame + 1e-8))
    return psnr_tensor

def reverse_tensor_range(x):
    x_min = x.min()
    x_max = x.max()
    
    x_reversed = (x_max + x_min) - x
    
    return x_reversed

def setup_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    torch.npu.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

def test(model, testdataloader, maxlen, gt, num_sigmas, device, logger, args):
    
    model.to(device)
    model.eval()
    model.flag = 'Test'

    preds_sigma = {}
    sigmas = torch.from_numpy(np.exp(np.linspace(np.log(args.sigma_high), np.log(args.sigma_low), args.num_sigmas))).float().to(device)

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0).to(device)
            label = item[1]
            length = item[2]

            length = int(length)
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)

            x_dot = visual.clone()
            for c, sigma in enumerate(sigmas):
                sigma_vec = torch.full((visual.shape[0],), float(0), device=device)
                # perturbed_x = visual + torch.randn_like(visual).to(device) * 0
                score = model(visual, sigma_vec)
                # x_hat = perturbed_x + (sigma**2) * score
                # score_norm = torch.norm(score, p=2, dim=-1)
                score_norm = score.abs().mean(dim=-1)
                # psnr_val = calculate_psnr(x_hat, visual)
                # current_layer_score = score_norm / (psnr_val + 1e-6)
                # x_dot = x_hat
                anomaly_score_c = score_norm
                anomaly_score_c = anomaly_score_c.reshape(anomaly_score_c.shape[0] * anomaly_score_c.shape[1])
                anomaly_score_c = anomaly_score_c[0:len_cur].squeeze(-1)

                if i == 0:
                    preds_sigma[c] = anomaly_score_c
                else:
                    preds_sigma[c] = torch.cat([preds_sigma[c], anomaly_score_c])

    # fs = torch.cat(fs, dim=0).detach().cpu().numpy()
    # np.save('clip_features_normal.npy', fs)

    for c in range(num_sigmas):
        # anomaly_score_c = reverse_tensor_range(preds_sigma[c]).cpu().numpy()
        anomaly_score_c = preds_sigma[c].cpu().numpy()
        anomaly_score_c = anomaly_score_c.tolist()
        
        roc_c = roc_auc_score(gt, np.repeat(anomaly_score_c, 1))
        ap_c = average_precision_score(gt, np.repeat(anomaly_score_c, 1))

    logger.info("sigma: %d AUC1: %.4f AP1: %.4f", c, roc_c, ap_c)

    return roc_c, ap_c


if __name__ == '__main__':
    device = "npu" if torch.npu.is_available() else "cpu"
    args = option.parser.parse_args()
    # setup_seed(4)

    label_map = dict({'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson', 'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion', 'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery', 'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing', 'Vandalism': 'Vandalism'})

    # testdataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    # testdataloader = DataLoader(testdataset, batch_size=1, shuffle=False)

    # test_dataset = XDDataset_read(args.visual_length, args.test_list, True, label_map)
    # testdataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    test_dataset = UBDataset(args.visual_length, args.test_list_ub, True)
    testdataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(label_map)
    gt = np.load(args.gt_path_ub)
    # gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    # gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    model = ncsn_trans(args.visual_width, args.visual_length, args.layer_ncsn, 1, args.num_sigmas, device)
    model.to(device)

    checkpoint_path = r'save_checkpoints/NCSN-pretrain-XD-2026-01-16-02-44-20/checkpoint.pth'
    # checkpoint_path = r'save_checkpoints/NCSN-pretrain-2026-01-05-04-05-42/checkpoint_anomaly.pth'
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    test(model, testdataloader, args.visual_length, gt, args.num_sigmas, device, logger, args)