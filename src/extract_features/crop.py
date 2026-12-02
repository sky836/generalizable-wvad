import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import cv2
import numpy as np
from multiprocessing import Pool, current_process, set_start_method
from functools import partial

import torch
import torch_npu

from tqdm import tqdm
from clip import clip
from PIL import Image
from torch.autograd import Variable

def load_frame(frame_file):
    
    data = Image.open(frame_file) 
    data = data.resize((340, 256), Image.LANCZOS)

    data = np.array(data)
    # data = data.astype(float)
    # data = (data * 2 / 255) - 1

    # assert(data.max()<=1.0)
    # assert(data.min()>=-1.0)

    return data

def oversample_data(data): # (39, 16, 224, 224, 2)  # 10 crop 
    # 5 个来自原始图像数据的切片（data_1 到 data_5）。5 个来自翻转图像数据的切片（data_f_1 到 data_f_5）。
    data_flip = np.array(data[:,:,:,::-1,:])  # 对图像进行水平翻转

    data_1 = np.array(data[:, :, :224, :224, :])  # 对图像进行切片
    data_2 = np.array(data[:, :, :224, -224:, :])  # 对图像进行切片
    data_3 = np.array(data[:, :, 16:240, 58:282, :])  # 对图像进行切片
    data_4 = np.array(data[:, :, -224:, :224, :])  # 对图像进行切片
    data_5 = np.array(data[:, :, -224:, -224:, :])  # 对图像进行切片

    data_f_1 = np.array(data_flip[:, :, :224, :224, :])  # 对已翻转的图像数据进行切片
    data_f_2 = np.array(data_flip[:, :, :224, -224:, :])  # 对已翻转的图像数据进行切片
    data_f_3 = np.array(data_flip[:, :, 16:240, 58:282, :])  # 对已翻转的图像数据进行切片
    data_f_4 = np.array(data_flip[:, :, -224:, :224, :])  # 对已翻转的图像数据进行切片
    data_f_5 = np.array(data_flip[:, :, -224:, -224:, :])  # 对已翻转的图像数据进行切片

    return [data_1, data_2, data_3, data_4, data_5,
        data_f_1, data_f_2, data_f_3, data_f_4, data_f_5]

def load_rgb_batch(frames_dir, rgb_files, 
                   frame_indices):  
    batch_data = np.zeros(frame_indices.shape + (256,340,3))
    for i in range(frame_indices.shape[0]):
        for j in range(frame_indices.shape[1]):
            batch_data[i,j,:,:,:] = load_frame(os.path.join(frames_dir, 
                rgb_files[frame_indices[i][j]]))
    return batch_data

def forward_batch(b_data,net):
    b_data = b_data.transpose([0, 4, 1, 2, 3])
    b_data = torch.from_numpy(b_data)   # b,c,t,h,w  # bx3x16x224x224
    with torch.no_grad():
        net.eval()
        b_data = Variable(b_data.npu()).float()
        b_features = net(b_data,feature_layer=5)
    b_features = b_features[0].data.cpu().numpy()[:,:,0,0,0]
    return b_features

def video_crop(video_frame, type):
    l = video_frame.shape[0]
    new_frame = []
    for i in range(l):
        img = cv2.resize(video_frame[i], dsize=(340, 256))
        new_frame.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    #1
    img = np.array(new_frame)
    if type == 0:
        img = img[:, 16:240, 58:282, :]
    #2
    elif type == 1:
        img = img[:, :224, :224, :]
    #3
    elif type == 2:
        img = img[:, :224, -224:, :]
    #4
    elif type == 3:
        img = img[:, -224:, :224, :]
    #5
    elif type == 4:
        img = img[:, -224:, -224:, :]
    #6
    elif type == 5:
        img = img[:, 16:240, 58:282, :]
        for i in range(img.shape[0]):
            img[i] = cv2.flip(img[i], 1)
    #7
    elif type == 6:
        img = img[:, :224, :224, :]
        for i in range(img.shape[0]):
            img[i] = cv2.flip(img[i], 1)
    #8
    elif type == 7:
        img = img[:, :224, -224:, :]
        for i in range(img.shape[0]):
            img[i] = cv2.flip(img[i], 1)
    #9
    elif type == 8:
        img = img[:, -224:, :224, :]
        for i in range(img.shape[0]):
            img[i] = cv2.flip(img[i], 1)
    #10
    elif type == 9:
        img = img[:, -224:, -224:, :]
        for i in range(img.shape[0]):
            img[i] = cv2.flip(img[i], 1)
    
    return img

def image_crop(image, type):
    img = cv2.resize(image, dsize=(340, 256))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    #1
    if type == 0:
        img = img[16:240, 58:282, :]
    #2
    elif type == 1:
        img = img[:224, :224, :]
    #3
    elif type == 2:
        img = img[:224, -224:, :]
    #4
    elif type == 3:
        img = img[-224:, :224, :]
    #5
    elif type == 4:
        img = img[-224:, -224:, :]
    #6
    elif type == 5:
        img = img[16:240, 58:282, :]
        img = cv2.flip(img, 1)
    #7
    elif type == 6:
        img = img[:224, :224, :]
        img = cv2.flip(img, 1)
    #8
    elif type == 7:
        img = img[:224, -224:, :]
        img = cv2.flip(img, 1)
    #9
    elif type == 8:
        img = img[-224:, :224, :]
        img = cv2.flip(img, 1)
    #10
    elif type == 9:
        img = img[-224:, -224:, :]
        img = cv2.flip(img, 1)
    
    return img

def run_wo10(args_item):
    video_dir, output_dir = args_item
    video_name = os.path.basename(video_dir)
    file_name = os.path.basename(os.path.dirname(video_dir))
    
    save_dir = os.path.join(output_dir, file_name)
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = os.path.join(save_dir, f'{video_name}_clip.npy')
    
    if os.path.exists(save_path):
        print(f"{video_name} has been extracted")
        return
    
    # 模型初始化
    device = "npu:" if torch.npu.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/16", device)
    model.eval()

    # 获取并排序帧列表
    rgb_files = sorted(
        [f for f in os.listdir(video_dir) if f.endswith('.jpg')],
        key=lambda x: int(x.split("_")[-1].split(".")[0])
    )
    
    frame_cnt = len(rgb_files)
    if frame_cnt == 0: return

    # 计算最终要提取的特征数量
    # 如果 clip_size=1, num_clips = frame_cnt
    # 如果 clip_size=8, 则每 8 帧取第 1 帧提特征
    clip_size=1
    num_clips = frame_cnt // clip_size
    
    batch_size = 32 
    full_features = np.zeros((num_clips, 512), dtype=np.float16)
    
    # 以 batch_size 为步长进行循环
    for clip_idx in range(0, num_clips, batch_size):
        batch_end = min(clip_idx + batch_size, num_clips)
        batch_inputs = []
        
        for i in range(clip_idx, batch_end):
            # 关键逻辑：根据 clip_size 寻找对应的帧索引
            # 例如 clip_size=5, i=0 时取第 0 帧, i=1 时取第 5 帧
            frame_idx = i * clip_size
            frame_path = os.path.join(video_dir, rgb_files[frame_idx])
            
            try:
                with Image.open(frame_path) as img:
                    processed = preprocess(img.convert('RGB'))
                    batch_inputs.append(processed)
            except Exception as e:
                print(f"Error at {frame_path}: {e}")
                batch_inputs.append(torch.zeros(3, 224, 224))
        
        # 批量推理
        if batch_inputs:
            input_tensor = torch.stack(batch_inputs).to(device)
            with torch.no_grad():
                features = model.encode_image(input_tensor)
            
            # 将特征存入对应切片
            full_features[clip_idx:batch_end] = features.cpu().numpy().astype(np.float16)
            del input_tensor, features

    np.save(save_path, full_features)
    print(f'{video_name} done: {num_clips} clips saved.')

def run(args_item):
    video_dir, output_dir = args_item
    video_name = os.path.basename(video_dir)
    file_name = os.path.basename(os.path.dirname(video_dir))
    
    save_dir = os.path.join(output_dir, file_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # 检查是否已完成处理
    if any(f.startswith(f"{video_name}_clip") for f in os.listdir(save_dir)):
        print(f"{video_name} has been extracted")
        return
    
    # worker_id = current_process()._identity[0] 
    # gpu_id = ((worker_id - 1) % 4) + 4  # 假设你有 4 张卡，编号 0, 1, 2, 3
    gpu_id = 4
    device = f"cuda:{gpu_id}"

    # 模型初始化
    model, preprocess = clip.load("ViT-B/16", device)
    model.eval()
    
    # 获取帧列表
    tag = video_name.split('_')[1]
    if len(tag) ==3 :
        rgb_files = sorted(
            [f for f in os.listdir(video_dir) if f.endswith('.jpg')],
            key=lambda x: int(x.split("_")[-1].split(".")[0])
        )
    else:
        rgb_files = sorted(
            [f for f in os.listdir(video_dir) if f.endswith('.jpg')],
            key=lambda x: int(x.split("_")[-1].split(".")[0])
        )
    
    clip_size = 1 
    batch_size = 32  # 适当增大批次大小以提高效率
    frame_cnt = len(rgb_files)
    num_clips = frame_cnt // clip_size
    
    # 初始化特征存储
    full_features = [np.zeros((num_clips, 512), dtype=np.float16) for _ in range(10)]
    
    # 逐批次处理
    for clip_idx in range(0, num_clips, batch_size):
        batch_end = min(clip_idx + batch_size, num_clips)
        current_batch_size = batch_end - clip_idx
        
        # 为当前批次初始化存储
        batch_inputs = [[] for _ in range(10)]
        
        # 处理当前批次中的每个clip
        for i in range(clip_idx, batch_end):
            frame_idx = i * clip_size
            frame_path = os.path.join(video_dir, rgb_files[frame_idx])
            
            try:
                img = Image.open(frame_path).convert('RGB')
                img = img.resize((340, 256), Image.LANCZOS)
                img_np = np.array(img)
                
                # 处理10种裁剪
                for crop_type in range(10):
                    cropped = image_crop(img_np, crop_type)
                    processed = preprocess(Image.fromarray(cropped))
                    batch_inputs[crop_type].append(processed)
                
                del img, img_np  # 及时释放内存
            except Exception as e:
                print(f"Error processing {frame_path}: {str(e)}")
                # 填充零向量
                return
        
        # 转换为张量并提取特征
        for crop_type in range(10):
            if not batch_inputs[crop_type]:
                continue
                
            input_tensor = torch.stack(batch_inputs[crop_type]).to(device)
            
            with torch.no_grad():
                features = model.encode_image(input_tensor)
            
            # 存储特征
            full_features[crop_type][clip_idx:batch_end] = (
                features.detach().cpu().numpy().astype(np.float16))
            
            del input_tensor, features  # 及时释放显存
    
    # 保存结果
    save_file_base = f'{video_name}_clip'
    for crop_type in range(10):
        save_path = os.path.join(save_dir, f'{save_file_base}_{crop_type}.npy')
        np.save(save_path, full_features[crop_type])
    
    print(f'{video_name} done: {frame_cnt} frames, {num_clips} clips')

if __name__ == '__main__':
    try:
        set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', default="rgb",type=str)
    parser.add_argument('--input_dir', default=r"/home/ma-user/work/datasets/UBNormal/frames",type=str)
    parser.add_argument('--output_dir',default=r"/home/ma-user/work/datasets/UBNormal/CLIP_L1_crop10", type=str)
    parser.add_argument('--sample_mode', default="oversample",type=str)
    parser.add_argument('--frequency', type=int, default=16)
    args = parser.parse_args()

    vid_list=[]
    for videos in os.listdir(args.input_dir):
        # Create subdir for each category
        output_subdir = os.path.join(args.output_dir, videos)
        if not os.path.exists(output_subdir):
            os.makedirs(output_subdir)

        # 01_001/*.jpg
        # vid_list.append((os.path.join(args.input_dir,videos),args.output_dir))
        
        # abuse/abuse001/*.jpg 
        for video in os.listdir(os.path.join(args.input_dir,videos)):
            save_file = '{}_{}_0.npy'.format(video, "clip")
            if save_file in os.listdir(output_subdir):
                print("{} has been extracted".format(video))
            else:
                vid_list.append((os.path.join(args.input_dir,videos,video),args.output_dir))

    begin_time = time.time()
    # for item in vid_list:
    #     run(item)
    with Pool(12) as pool:
        for _ in tqdm(pool.imap_unordered(run, vid_list), total=len(vid_list)):
            pass
    print('cost:', time.time()-begin_time)

    # device = "npu:" if torch.npu.is_available() else "cpu"
    # model, preprocess = clip.load("ViT-B/16", device)

    # video = np.zeros([3, 320, 240, 3], dtype=np.uint8)
    # corp_video = video_crop(video, 0)

    # video_features = torch.zeros(0).to(device)
    # with torch.no_grad():
    #     for i in range(video.shape[0]):
    #         img = Image.fromarray(corp_video[i])
    #         img = preprocess(img).unsqueeze(0).to(device)
    #         feature = model.encode_image(img)
    #         video_features = torch.cat([video_features, feature], dim=0)
            
    # video_features = video_features.detach().cpu().numpy()
    # np.save('save_path', video_features)