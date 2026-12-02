import pandas as pd

# 1. 加载数据
df = pd.read_csv('list/UCF/full/ucf_clip_train_test.csv_urdmu_frame_score.csv')

# 2. 处理路径：提取不含增强编号的基础路径 (video_path)
# 逻辑：匹配到 "__数字.npy" 之前的部分
# 示例：/.../Abuse001_x264__0.npy -> /.../Abuse001_x264
df['video_path'] = df['path'].str.replace(r'__\d+\.npy$', '', regex=True)

# 3. 选出所有的分数列 (score_0 到 score_10)
# 根据你之前的代码逻辑，这里排除了第一个元素（可能是 score_0 或其他列）
score_cols = [c for c in df.columns if 'score_' in c][1:]

# 4. 执行聚合
# 第一步：计算当前行（单个增强文件）的平均分
df['row_mean'] = df[score_cols].mean(axis=1)

# 第二步：按基础路径 video_path 和 帧索引 聚合，求 10 种增强的平均值
final_curve = df.groupby(['video_path', 'frame_index'])['row_mean'].mean().reset_index()

# 5. 查看结果
# 此时列名已变为：video_path, frame_index, row_mean
print(final_curve.head())

# 6. 保存结果
final_curve.to_csv('aggregated_video_scores.csv', index=False)