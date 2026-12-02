import os
import re
import numpy as np
import pandas as pd

feature_list = 'list/UBNormal/ub_CLIP_test.csv'
lists = pd.read_csv(feature_list)

root_path = '/home/ma-user/work/datasets/UBNormal/frames'

cnt = 0
l = 0
for idx in range(lists.shape[0]):
    fea = np.load(lists.loc[idx]['path'])
    l += fea.shape[0]
    name = lists.loc[idx]['label']
    scene_name = re.search(r'scene_(\d+)', name)
    num = scene_name.group(1)
    scene_name = f"Scene{num}"

    video_path = root_path + '/' + scene_name + '/' + name
    
    if os.path.isdir(video_path):
        frame_files = [
                f for f in os.listdir(video_path)
                if f.lower().endswith(('.jpg'))
            ]
        num_frames = len(frame_files)
        cnt += num_frames

num_video = lists.shape[0]
print(f"Total frames across all videos: {cnt}")
print(l / num_video)
