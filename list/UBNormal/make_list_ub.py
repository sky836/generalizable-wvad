import os
import re
import csv

root_path = '/home/ma-user/work/datasets/UBNormal/CLIP_L1_crop10'

abnormal_txt = 'list/UBNormal/abnormal_validation_video_names.txt'
abnormal_files = list(open(abnormal_txt))
normal_txt = 'list/UBNormal/normal_validation_video_names.txt'
normal_files = list(open(normal_txt))

with open('list/UBNormal/ub_CLIP_val.csv', 'w+') as f:
    writer = csv.writer(f)
    writer.writerow(['path', 'label'])

    for file in abnormal_files:
        file = file.rstrip('\n')
        scene_name = re.search(r'scene_(\d+)', file)
        num = scene_name.group(1)
        scene_name = f"Scene{num}"

        filename = root_path + '/' + scene_name + '/'  + file + '_clip_0.npy'
        if os.path.exists(filename):
            filename = filename[:-5]
            for i in range(0, 10, 1):
                writer.writerow([filename + str(i) + '.npy', file])
    
    for file in normal_files:
        file = file.rstrip('\n')
        scene_name = re.search(r'scene_(\d+)', file)
        num = scene_name.group(1)
        scene_name = f"Scene{num}"

        filename = root_path + '/' + scene_name + '/'  + file + '_clip_0.npy'
        if os.path.exists(filename):
            filename = filename[:-5]
            for i in range(0, 10, 1):
                writer.writerow([filename + str(i) + '.npy', file])
