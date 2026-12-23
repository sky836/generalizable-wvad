import os
import re
import numpy as np
import torch
import torch_npu

import torch
import torch.utils.data as data
import pandas as pd
import utils.tools as tools

class UCFDataset_read(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.normal = normal
        
        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df['label'] == 'Normal']
        elif test_mode == False:
            self.df = self.df.loc[self.df['label'] != 'Normal']
        self.df = self.df.reset_index(drop=True)

        print(f"Loading data into memory for {file_path}...")
        self.data_list = []
        self.labels = []
        
        for index in range(len(self.df)):
            raw_feature = np.load(self.df.loc[index]['path'])
            
            if self.test_mode == False:
                feat, length = tools.process_feat(raw_feature.squeeze(), self.clip_dim)
            else:
                feat, length = tools.process_split(raw_feature, self.clip_dim)
            
            self.data_list.append((torch.tensor(feat), length, self.df.loc[index]['path']))
            self.labels.append(self.df.loc[index]['label'])
            
        print(f"Successfully loaded {len(self.data_list)} samples.")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        clip_feature, clip_length, path = self.data_list[index]
        clip_label = self.labels[index]

        return clip_feature, clip_label, clip_length, path

class UCFDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.normal = normal
        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df['label'] == 'Normal']
            self.df = self.df.reset_index()
        elif test_mode == False:
            self.df = self.df.loc[self.df['label'] != 'Normal']
            self.df = self.df.reset_index()
        # elif test_mode == True:
        #     self.df = self.df.iloc[1::10]
        #     self.df = self.df.reset_index()
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        clip_feature = np.load(self.df.loc[index]['path'], mmap_mode='r')
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature.squeeze(), self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]['label']
        
        # path = self.df.loc[index]['path'].replace('UCFClipFeatures/UCFClipFeatures', 'AugFeatures')
        # os.makedirs(os.path.dirname(path), exist_ok=True)

        return clip_feature, clip_label, clip_length

class XDDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        clip_feature = np.load(self.df.loc[index]['path'])
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]['label']
        return clip_feature, clip_label, clip_length
    
class XDDataset2(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        # self.label_map = label_map
        self.normal = normal

        # Set the audio feature root directory
        # sub_dir = 'test' if test_mode else 'train'
        # self.audio_root = f'/home/ma-user/work/datasets/XD_Violence/audio/vggish-features/{sub_dir}'

        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df['label'] == 'A']
            self.df = self.df.reset_index()
        elif test_mode == False:
            self.df = self.df.loc[self.df['label'] != 'A']
            self.df = self.df.reset_index()
        # elif test_mode == True:
        #     self.df = self.df.iloc[1::5]
        #     self.df = self.df.reset_index()
        
        # # ========== 1. Load anomaly event counts ==========
        # self.event_count_map = {}
        # event_file = 'list/XD/annotations_multiclasses.txt'
        # if event_file is not None:
        #     with open(event_file, 'r', encoding='utf-8') as f:
        #         for line in f:
        #             line = line.strip()
        #             if not line:
        #                 continue
        #             parts = line.split()
        #             video_name = parts[0]  # The first field is the video name

        #             # Exclude normal class A from label_map to obtain the anomaly classes
        #             abnormal_tags = [k for k in label_map.keys() if k != 'A']

        #             # Count the anomaly class entries in this row as events
        #             event_count = sum(
        #                 1 for x in parts[1:]  # Skip the video name
        #                 if any(x.startswith(tag) for tag in abnormal_tags)
        #             )

        #             self.event_count_map[video_name] = event_count
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        visual_path = self.df.loc[index]['path']
        clip_feature = np.load(visual_path, mmap_mode='r')
        # # Replace the __0.npy filename suffix with __vggish.npy
        # v_file_name = os.path.basename(visual_path) # Example: ...__label_A__0.npy
        # audio_file_name = re.sub(r'__\d+\.npy$', '__vggish.npy', v_file_name)
        # audio_path = os.path.join(self.audio_root, audio_file_name)
        # audio_feature = np.load(audio_path, mmap_mode='r')

        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature.squeeze(), self.clip_dim)
            # audio_feature, _ = tools.process_feat(audio_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)
            # audio_feature, _ = tools.process_split(audio_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        # audio_feature = torch.tensor(audio_feature)
        clip_label = self.df.loc[index]['label'].split('-')[0]
        
        # video_name = self.df.loc[index, 'path'].split('/')[-1].rsplit('.', 1)[0]
        # video_name = re.sub(r'__\d+$', '', video_name)
        # event_count = self.event_count_map.get(video_name, 0)
        
        return clip_feature, clip_label, clip_length

class XDDataset_read(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map
        self.normal = normal
        
        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df['label'] == 'A']
            self.df = self.df.reset_index(drop=True)
        elif test_mode == False:
            self.df = self.df.loc[self.df['label'] != 'A']
            self.df = self.df.reset_index(drop=True)

        self.event_count_map = {}
        event_file = 'list/XD/annotations_multiclasses.txt'
        try:
            with open(event_file, 'r', encoding='utf-8') as f:
                abnormal_tags = [k for k in label_map.keys() if k != 'A']
                for line in f:
                    parts = line.strip().split()
                    if not parts: continue
                    video_name = parts[0]
                    event_count = sum(1 for x in parts[1:] if any(x.startswith(tag) for tag in abnormal_tags))
                    self.event_count_map[video_name] = event_count
        except FileNotFoundError:
            print(f"Warning: {event_file} not found.")

        print(f"Loading data into memory ({'Test' if test_mode else 'Train'} mode)...")
        self.features = []
        self.labels = []
        self.lengths = []
        self.event_counts = []
        self.paths = []

        for i in range(len(self.df)):
            raw_feature = np.load(self.df.loc[i]['path'])
            
            if self.test_mode == False:
                feat, length = tools.process_feat(raw_feature, self.clip_dim)
            else:
                feat, length = tools.process_split(raw_feature, self.clip_dim)
            
            label = self.df.loc[i]['label'].split('-')[0]
            
            path_str = self.df.loc[i, 'path']
            video_name = path_str.split('/')[-1].rsplit('.', 1)[0]
            video_name = re.sub(r'__\d+$', '', video_name)
            event_count = self.event_count_map.get(video_name, 0)

            self.features.append(torch.tensor(feat))
            self.labels.append(label)
            self.lengths.append(length)
            self.event_counts.append(event_count)
            self.paths.append(self.df.loc[i]['path'])
            
        print(f"Successfully loaded {len(self.features)} samples.")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index], self.lengths[index], self.paths[index]
    

class FadDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.normal = normal
        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df['label'] == 0]
            self.df = self.df.reset_index()
        elif test_mode == False:
            self.df = self.df.loc[self.df['label'] != 0]
            self.df = self.df.reset_index()
        elif test_mode == True:
            self.df = self.df[self.df['path'].str.endswith('_0.npy')]
            self.df = self.df.reset_index()
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        clip_feature = np.load(self.df.loc[index]['path'])
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]['label']
        return clip_feature, clip_label, clip_length

class UBDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.normal = normal
        mask = self.df['label'].str.startswith('normal')
        if normal == True and test_mode == False:
            self.df = self.df[mask]
            self.df = self.df.reset_index()
        elif test_mode == False:
            self.df = self.df[~mask]
            self.df = self.df.reset_index()
        elif test_mode == True:
            self.df = self.df.iloc[1::10]
            self.df = self.df.reset_index()
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        clip_feature = np.load(self.df.loc[index]['path'], mmap_mode='r')

        clip_len = 1
        lens = (clip_feature.shape[0] + 1) * clip_len 

        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature.squeeze(), self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]['label']
        
        # path = self.df.loc[index]['path'].replace('UCFClipFeatures/UCFClipFeatures', 'AugFeatures')
        # os.makedirs(os.path.dirname(path), exist_ok=True)

        # Frame labels are available for the UBnormal training set
        # if self.test_mode == False:
        #     name = self.df.loc[index]['label']
        #     root_path = '/home/ma-user/work/datasets/UBNormal/ubnormal'
        #     scene_name = re.search(r'scene_(\d+)', name)
        #     num = scene_name.group(1)
        #     scene_name = f"Scene{num}"
        #     gt_vec = np.zeros(lens).astype(np.float32)  # Training frame labels

        #     label = name.split('_')[0]
        #     if label != 'normal':
        #         annotation_path = f"{root_path}/{scene_name}/{name}_annotations/{name}_tracks.txt"
        #         with open(annotation_path, 'r') as f:
        #             for line in f:
        #                 items = line.strip().split(',')
                        
        #                 obj_id = int(float(items[0]))    # Unused
        #                 begin  = int(float(items[1]))    # Start frame
        #                 end    = int(float(items[2]))    # End frame

        #                 if begin >= 0 and end > begin and end <= lens:
        #                     gt_vec[begin:end] = 1.0
        #     gt_vec = gt_vec[::clip_len][:, np.newaxis]
        #     gt_vec, _ = tools.process_feat(gt_vec, self.clip_dim)

        #     return clip_feature, clip_label, clip_length
        
        return clip_feature, clip_label, clip_length


class MsadDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.normal = normal
        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df['label'] == 'Normal']
            self.df = self.df.reset_index()
        elif test_mode == False:
            self.df = self.df.loc[self.df['label'] != 'Normal']
            self.df = self.df.reset_index()
        elif test_mode == True:
            self.df = self.df.iloc[1::10]
            self.df = self.df.reset_index()
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        clip_feature = np.load(self.df.loc[index]['path'], mmap_mode='r')
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature.squeeze(), self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]['label']
        
        # path = self.df.loc[index]['path'].replace('UCFClipFeatures/UCFClipFeatures', 'AugFeatures')
        # os.makedirs(os.path.dirname(path), exist_ok=True)

        return clip_feature, clip_label, clip_length