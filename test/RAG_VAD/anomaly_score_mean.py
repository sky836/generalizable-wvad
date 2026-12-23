import pandas as pd

# 1. Load the data
df = pd.read_csv('list/UCF/full/ucf_clip_train_test.csv_urdmu_frame_score.csv')

# 2. Extract the base video_path without the augmentation index
# Match the prefix before __<index>.npy
# Example: /.../Abuse001_x264__0.npy -> /.../Abuse001_x264
df['video_path'] = df['path'].str.replace(r'__\d+\.npy$', '', regex=True)

# 3. Select the score columns (score_0 to score_10)
# Skip the first entry in the selected columns
score_cols = [c for c in df.columns if 'score_' in c][1:]

# 4. Aggregate scores
# First, average the scores in each row for one augmented view
df['row_mean'] = df[score_cols].mean(axis=1)

# Then average the ten views by video_path and frame index
final_curve = df.groupby(['video_path', 'frame_index'])['row_mean'].mean().reset_index()

# 5. Inspect the results
# The columns are now video_path, frame_index, and row_mean
print(final_curve.head())

# 6. Save the results
final_curve.to_csv('aggregated_video_scores.csv', index=False)