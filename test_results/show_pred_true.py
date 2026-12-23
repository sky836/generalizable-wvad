import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

import torch.nn.functional as F

def show(indexs, gt, pred1, pred2=None, save_path=None):
    plt.figure(figsize=(5, 5))
    plt.plot(indexs, gt, label='Ground Truth', linewidth=1)
    plt.plot(indexs, pred1, label='Prediction bce', linewidth=1)
    if pred2 is not None:
        plt.plot(indexs, pred2, label='Prediction bce*Aatt', linewidth=1)
    plt.ylim(-0.01, 1.01)

    plt.title(f'Frame-level Anomaly Score [{start} - {end})')
    plt.xlabel('Frame Index')
    plt.ylabel('Anomaly Score')
    plt.legend()

    # Label the x-axis with video names and frame numbers
    l = gt.shape[0]
    xtick_stride = max(l // 16, 1)
    plt.xticks(
        ticks=range(0, l, xtick_stride),
        # labels=[video_frame_names[i] for i in range(start, end, xtick_stride)],
        rotation=45,
        fontsize=8
    )

    plt.tight_layout()
    plt.show()
    # plt.savefig(save_path, dpi=300)   # Save the figure
    # print(f"Saved figure to: {save_path}")


gt = np.load('list/UCF/gt_ucf.npy', allow_pickle=True)
# pred = np.load('test_results/UCF/MOME_bceAatt_1attn_0_0000025ba_0_01r')
pred2 = np.load('test_results/UCF/88_32/pred.npy')
# window_size = 8*10
# pred_smooth = np.convolve(pred2, np.ones(window_size) / window_size, mode='same')
ROC_pred = roc_auc_score(gt, pred2)
# ROC_pred_Smooth = roc_auc_score(gt, pred_smooth)
ap_pred = average_precision_score(gt, pred2)
# ap_pred_Smooth = average_precision_score(gt, pred2)
print(ROC_pred, '|', ap_pred)
# print(ROC_pred_Smooth, '|', ap_pred_Smooth)

ucf_video_path_test = pd.read_csv('list/UCF/ucf_video_rgbtest.csv', header=None)
frame_counts = []
for idx, row in ucf_video_path_test.iterrows():
    video_path = row[0]
    with os.scandir(video_path) as entries:
        num_files = sum(1 for entry in entries if entry.is_file())
    frame_counts.append(num_files)


processed_counts = [(x // 16)*16  for x in frame_counts]

# Build frame names
video_names = [path[0].split('/')[-1] for path in ucf_video_path_test.values]

# Repeat each video name N times, once per processed frame
video_frame_names = []
for name, count in zip(video_names, processed_counts):
    for i in range(count):
        video_frame_names.append(f"{name}-{i+1}")  # Number frames starting at 1

save_path = 'test_results/XD/dsm_ovd'
total_frames = len(video_frame_names)
window_size = 16*1000
for i in range(0, total_frames, window_size):
    start = i
    end = min(start + window_size, total_frames)
    indexs = video_frame_names[start:end]
    show(indexs, gt[start:end], pred2[start:end], None, save_path)

