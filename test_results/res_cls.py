from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


pred_path = 'test_results/UCF/88_03/MOME_w_C10/pred.npy'
gt_path = 'list/UCF/gt_ucf.npy'
test_features_path = 'list/UCF/ucf_CLIP_rgbtest.csv'

pred = np.load(pred_path)
gt = np.load(gt_path)
df = pd.read_csv(test_features_path)

All_auc = roc_auc_score(gt, pred)

category_preds = defaultdict(list)
category_gts = defaultdict(list)
s = e = 0
pos = 0
for idx, row in df.iterrows():
    path = row['path']
    label = row['label']
    f = np.load(path)
    l = f.shape[0] * 16

    e += l

    # Collect frame data by class
    category_preds[label].append(pred[s:e])
    category_gts[label].append(gt[s:e])

    s = e

    if label == 'Vandalism':
        pos = e

Anomaly_pred = pred[:pos]
Anomaly_gt = gt[:pos]
A_auc = roc_auc_score(Anomaly_gt, Anomaly_pred)

# Concatenate all frames within each class
for label in category_preds:
    category_preds[label] = np.concatenate(category_preds[label])
    category_gts[label] = np.concatenate(category_gts[label])

    gts = category_gts[label]
    preds = category_preds[label]

    if label == 'Normal':
        continue

    auc = roc_auc_score(gts, preds)
    print(f"{label}: AUC = {auc*100:.2f}")


print(f"Anomaly_pred: AUC = {A_auc*100:.2f}")
print(f"AUC = {All_auc*100:.2f}")