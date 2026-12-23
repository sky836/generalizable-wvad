import numpy as np
import pandas as pd
import os

feature_list_path = 'list/MSAD/MSAD_CLIP_WS_Test.csv'  # Feature list CSV
annotation_path = 'list/MSAD/anomaly_annotation.csv' # Annotation CSV
save_path = 'list/MSAD/gt_msad.npy'
clip_len = 16

# 1. Load the data
feature_df = pd.read_csv(feature_list_path)
anno_df = pd.read_csv(annotation_path)

# Index annotations by video ID for fast lookup, e.g., {'Assault_2': [start, end, total]}
anno_dict = {}
for _, row in anno_df.iterrows():
    # Match the column names in the annotation CSV
    anno_dict[row['name']] = {
        'start': int(row['starting frame of anomaly']),
        'end': int(row['ending frame of anomaly']),
        'total': int(row['total frames'])
    }

gt_all = []
count = 0

# 2. Iterate over feature files
for idx in range(len(feature_df)):
    full_path = feature_df.loc[idx, 'path']
    
    # Extract the video ID, e.g., Assault_2 from Assault_2_clip.npy
    file_name_with_ext = os.path.basename(full_path)
    video_name = file_name_with_ext.replace('_clip.npy', '')
    
    # Load features to check frame alignment
    # At one feature per 16 frames, the feature count times 16 approximates the frame count
    fea = np.load(full_path)
    # Compute the covered length as lens = fea.shape[0] * clip_len
    # Alternatively, use the total frame count from the annotations
    
    if video_name in anno_dict:
        info = anno_dict[video_name]
        total_f = info['total']
        start_f = info['start']
        end_f = info['end']
        
        # Initialize frame labels for this video
        gt_vec = np.zeros(total_f, dtype=np.float32)
        
        # Mark anomalous frames, accounting for one-based frame indices
        # For start_f=1 and end_f=515, mark all 515 frames as anomalous
        if start_f != -1 and end_f != -1:
            # Convert one-based annotations to zero-based indices
            s_idx = max(0, start_f - 1)
            e_idx = min(total_f, end_f)
            gt_vec[s_idx:e_idx] = 1.0
            count += 1
        
        # Align VadCLIP labels with features by downsampling or trimming as needed
        # For a stride of 16, align the ground truth with fea.shape[0] * 16 frames
        actual_len = fea.shape[0] * clip_len
        
        # Trim or pad gt_vec to the number of frames covered by the features
        if len(gt_vec) > actual_len:
            gt_vec = gt_vec[:actual_len]
        else:
            gt_vec = np.pad(gt_vec, (0, max(0, actual_len - len(gt_vec))), 'constant')
            
        gt_all.extend(gt_vec)
    else:
        # Normal or unannotated video
        # Create zero labels for the full feature duration
        actual_len = fea.shape[0] * clip_len
        gt_all.extend(np.zeros(actual_len, dtype=np.float32))

# 3. Save the results
gt_all = np.array(gt_all)
print(f"处理完成！找到异常视频数: {count}")
print(f"总帧数 (GT 长度): {len(gt_all)}")
np.save(save_path, gt_all)