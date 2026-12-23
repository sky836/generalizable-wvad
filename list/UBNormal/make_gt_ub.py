import re
import numpy as np
import pandas as pd

clip_len = 1

feature_list = 'list/UBNormal/ub_CLIP_test.csv'
lists = pd.read_csv(feature_list)

video_path = '/home/ma-user/work/datasets/UBNormal/ubnormal'
root_path = '/home/ma-user/work/datasets/UBNormal/ubnormal'

gt = []
count = 0

for idx in range(lists.shape[0]):
    path = lists.loc[idx]['path']
    name = lists.loc[idx]['label']
    
    scene_name = re.search(r'scene_(\d+)', name)
    num = scene_name.group(1)
    scene_name = f"Scene{num}"
    label = name.split('_')[0]

    if '_clip_5.npy' not in path:
        continue
    
    fea = np.load(path)
    lens = (fea.shape[0] + 1) * clip_len
    gt_vec = np.zeros(lens).astype(np.float32)

    if label != 'normal':
        annotation_path = f"{root_path}/{scene_name}/{name}_annotations/{name}_tracks.txt"
        with open(annotation_path, 'r') as f:
            for line in f:
                items = line.strip().split(',')
                
                obj_id = int(float(items[0]))    # Unused
                begin  = int(float(items[1]))    # Start frame
                end    = int(float(items[2]))    # End frame

                if begin >= 0 and end > begin and end <= lens:
                    gt_vec[begin:end] = 1.0

    gt.extend(gt_vec[:-clip_len])

print(len(gt))
np.save('list/UBNormal/gt_ub_test.npy', gt)
