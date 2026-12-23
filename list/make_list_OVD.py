import pandas as pd

# Read the file
# df = pd.read_csv('VadCLIP/list/UCF/ucf_CLIP_rgb.csv')
df_xd = pd.read_csv('VadCLIP/list/XD/i3d_train_list_less4_split.csv')

# # Classes to retain
# keep_classes = [
#     'Abuse', 'Assault', 'Burglary', 'Normal',
#     'RoadAccidents', 'Robbery', 'Stealing'
# ]

# # Keep only classes in keep_classes
# df_filtered = df[df['label'].isin(keep_classes)]

# # df_filtered.to_csv('ucf_CLIP_rgb_OVD.csv', index=False)

# print(df_filtered.head())
# print("Remaining classes:", df_filtered['label'].unique())
# print("Filtered count:", len(df_filtered))


# keep_main_classes = ['A', 'B1', 'B2', 'B6', 'B4', 'B5', 'G']
keep_main_classes = ['A', 'B1', 'B2', 'B6']  # base
# keep_main_classes = ['A', 'G', 'B4', 'B5']  # novel
def keep_single_class(label):
    """
    Check whether the label represents a single class.
    1) A has one class and is retained.
    2) B2-0-0 has one class component.
    3) B6-B2-0 has multiple classes and is excluded.
    """
    parts = label.split('-')

    # Case 1: Class A
    if label == 'A':
        return True

    # Find components that begin with a letter, e.g., B2
    alpha_parts = [p for p in parts if p[0].isalpha()]

    # A single class has one such component, e.g., B2
    if len(alpha_parts) != 1:
        return False

    # Get the main class, e.g., 'B2'
    main_class = alpha_parts[0]

    return main_class in keep_main_classes

def keep_only_all_in_keep(label):
    """
    Keep a multi-label sample only if all classes belong to keep_main_classes.
    Examples:
        A -> keep
        B2-0-0 -> keep
        B6-B2-0 -> keep
        B3-B1-0 -> discard (B3 is excluded)
    """
    parts = label.split('-')

    # Extract class components such as B2, B6, and B1
    alpha_parts = [p for p in parts if p and p[0].isalpha()]

    # All components must belong to keep_main_classes
    return all(p in keep_main_classes for p in alpha_parts)


df_filtered = df_xd[df_xd['label'].apply(keep_single_class)]
df_filtered.to_csv('xd_I3D_rgbtrain_OVD.csv', index=False)
print(df_filtered.head())
print("剩余类别：", df_filtered['label'].unique())
print("数量：", len(df_filtered))
print(df_xd['label'].unique())