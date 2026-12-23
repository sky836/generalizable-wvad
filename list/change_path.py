import pandas as pd

def change_prePath(df, old_path_prefix, new_path_prefix, path):
    # mask = df['label'] != 'Normal'

    # Replace paths
    # df.loc[mask, 'path'] = df.loc[mask, 'path'].str.replace(old_path_prefix, new_path_prefix)
    df['path'] = df['path'].str.replace(old_path_prefix, new_path_prefix)

    # I3D files only
    # df['path'] = df['path'].str.replace(r'__0\.npy$', '.npy', regex=True)

    # Use only the specified CLIP files
    # df['path'] = df['path'].str.replace(r'__([0-9]+)\.npy$', r'_clip_\1.npy', regex=True)

    # Save the updated CSV
    df.to_csv(path, index=False)


# Read the CSV file
path_0 = 'list/UCF/sample_ovd1_list/ucf_CLIP_rgb_ovd1.csv'
path_1 = 'list/UCF/sample_ovd3_list/ucf_CLIP_rgb_ovd3.csv'
path_2 = 'list/UCF/sample_ovd6_list/ucf_CLIP_rgb_ovd6.csv'
path_3 = 'list/UCF/sample_ovd9_list/ucf_CLIP_rgb_ovd9.csv'
# path_4 = 'list/UCF/ucf_CLIP_samples_noisy.csv'
df_0 = pd.read_csv(path_0)
df_1 = pd.read_csv(path_1)
df_2 = pd.read_csv(path_2)
df_3 = pd.read_csv(path_3)
# df_4 = pd.read_csv(path_4)

# Define the old and new paths
old_path_prefix = '/data3/sunbo/datasets/UCFClipFeatures/UCFClipFeatures'
new_path_prefix = "/home/ma-user/work/datasets/ucf/UCFClipFeatures"  # Set the destination path

change_prePath(df_0, old_path_prefix, new_path_prefix, path_0)
change_prePath(df_1, old_path_prefix, new_path_prefix, path_1)
change_prePath(df_2, old_path_prefix, new_path_prefix, path_2)
change_prePath(df_3, old_path_prefix, new_path_prefix, path_3)
# change_prePath(df_4, old_path_prefix, new_path_prefix, path_4)


