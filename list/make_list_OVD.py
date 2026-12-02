import pandas as pd

# 读入文件
# df = pd.read_csv('VadCLIP/list/UCF/ucf_CLIP_rgb.csv')
df_xd = pd.read_csv('VadCLIP/list/XD/i3d_train_list_less4_split.csv')

# # 你要保留的类别
# keep_classes = [
#     'Abuse', 'Assault', 'Burglary', 'Normal',
#     'RoadAccidents', 'Robbery', 'Stealing'
# ]

# # 过滤，只保留 keep_classes 中的类别
# df_filtered = df[df['label'].isin(keep_classes)]

# # df_filtered.to_csv('ucf_CLIP_rgb_OVD.csv', index=False)

# print(df_filtered.head())
# print("剩余类别:", df_filtered['label'].unique())
# print("过滤后数量:", len(df_filtered))


# keep_main_classes = ['A', 'B1', 'B2', 'B6', 'B4', 'B5', 'G']
keep_main_classes = ['A', 'B1', 'B2', 'B6']  # base
# keep_main_classes = ['A', 'G', 'B4', 'B5']  # novel
def keep_single_class(label):
    """
    判断是否是单一类别：
    1) A -> 单一类别，直接保留
    2) B2-0-0 -> 单一类别（字母段只有一个）
    3) B6-B2-0 -> 多类别 -> 删除
    """
    parts = label.split('-')

    # Case 1: A 类别
    if label == 'A':
        return True

    # 找出所有字母开头的部分（例如B2）
    alpha_parts = [p for p in parts if p[0].isalpha()]

    # 单一类别：只有一个字母段，例如 B2
    if len(alpha_parts) != 1:
        return False

    # 获取主类别，如 'B2'
    main_class = alpha_parts[0]

    return main_class in keep_main_classes

def keep_only_all_in_keep(label):
    """
    多类别必须全部属于 keep_main_classes 才保留。
    例：
        A -> 保留
        B2-0-0 -> 保留
        B6-B2-0 -> 保留
        B3-B1-0 -> 删除 (B3 不在 keep)
    """
    parts = label.split('-')

    # 提取如 B2、B6、B1 的字母段
    alpha_parts = [p for p in parts if p and p[0].isalpha()]

    # 所有部分都必须在 keep_main_classes
    return all(p in keep_main_classes for p in alpha_parts)


df_filtered = df_xd[df_xd['label'].apply(keep_single_class)]
df_filtered.to_csv('xd_I3D_rgbtrain_OVD.csv', index=False)
print(df_filtered.head())
print("剩余类别：", df_filtered['label'].unique())
print("数量：", len(df_filtered))
print(df_xd['label'].unique())