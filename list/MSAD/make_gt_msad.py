import numpy as np
import pandas as pd
import os

feature_list_path = 'list/MSAD/MSAD_CLIP_WS_Test.csv'  # 你的特征列表 CSV
annotation_path = 'list/MSAD/anomaly_annotation.csv' # 你的注释 CSV
save_path = 'list/MSAD/gt_msad.npy'
clip_len = 16

# 1. 加载数据
feature_df = pd.read_csv(feature_list_path)
anno_df = pd.read_csv(annotation_path)

# 将注释转为字典方便快速查询: { 'Assault_2': [start, end, total], ... }
anno_dict = {}
for _, row in anno_df.iterrows():
    # 注意：根据你的 CSV 列名进行匹配
    anno_dict[row['name']] = {
        'start': int(row['starting frame of anomaly']),
        'end': int(row['ending frame of anomaly']),
        'total': int(row['total frames'])
    }

gt_all = []
count = 0

# 2. 遍历特征文件列表
for idx in range(len(feature_df)):
    full_path = feature_df.loc[idx, 'path']
    
    # 提取文件名，例如从 /.../Assault_2_clip.npy 提取出 Assault_2
    file_name_with_ext = os.path.basename(full_path)
    video_name = file_name_with_ext.replace('_clip.npy', '')
    
    # 加载特征以确定实际帧数对齐（可选，但建议这样做）
    # 如果你的特征是每 16 帧取一个，那么特征数量 * 16 应该接近总帧数
    fea = np.load(full_path)
    # 按照你的逻辑：lens = (fea.shape[0]) * clip_len
    # 或者直接使用注释文件里的 total frames
    
    if video_name in anno_dict:
        info = anno_dict[video_name]
        total_f = info['total']
        start_f = info['start']
        end_f = info['end']
        
        # 创建该视频的逐帧标签向量
        gt_vec = np.zeros(total_f, dtype=np.float32)
        
        # 填充异常标签 (注意：通常起始帧从1开始，数组索引需减1)
        # 如果 start_f 为 1, end_f 为 515，则全段异常
        if start_f != -1 and end_f != -1:
            # 修正索引偏移（如果你的标注是从1开始计数的）
            s_idx = max(0, start_f - 1)
            e_idx = min(total_f, end_f)
            gt_vec[s_idx:e_idx] = 1.0
            count += 1
        
        # 关键点：VadCLIP 通常需要将标签下采样或裁剪到与特征长度一致
        # 如果你的特征是每 16 帧一个，这里需要保证 gt 长度和 (fea.shape[0] * 16) 对齐
        actual_len = fea.shape[0] * clip_len
        
        # 裁剪或填充 gt_vec 使其长度等于特征覆盖的长度
        if len(gt_vec) > actual_len:
            gt_vec = gt_vec[:actual_len]
        else:
            gt_vec = np.pad(gt_vec, (0, max(0, actual_len - len(gt_vec))), 'constant')
            
        gt_all.extend(gt_vec)
    else:
        # 如果是 Normal 视频或不在注释中
        # 根据特征长度生成全 0
        actual_len = fea.shape[0] * clip_len
        gt_all.extend(np.zeros(actual_len, dtype=np.float32))

# 3. 保存结果
gt_all = np.array(gt_all)
print(f"处理完成！找到异常视频数: {count}")
print(f"总帧数 (GT 长度): {len(gt_all)}")
np.save(save_path, gt_all)