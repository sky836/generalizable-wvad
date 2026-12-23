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
    # Take five crops from the original image (data_1 to data_5) and five from its mirror (data_f_1 to data_f_5).
    data_flip = np.array(data[:,:,:,::-1,:])  # Flip the image horizontally

    data_1 = np.array(data[:, :, :224, :224, :])  # Crop the original image
    data_2 = np.array(data[:, :, :224, -224:, :])  # Crop the original image
    data_3 = np.array(data[:, :, 16:240, 58:282, :])  # Crop the original image
    data_4 = np.array(data[:, :, -224:, :224, :])  # Crop the original image
    data_5 = np.array(data[:, :, -224:, -224:, :])  # Crop the original image

    data_f_1 = np.array(data_flip[:, :, :224, :224, :])  # Crop the flipped image
    data_f_2 = np.array(data_flip[:, :, :224, -224:, :])  # Crop the flipped image
    data_f_3 = np.array(data_flip[:, :, 16:240, 58:282, :])  # Crop the flipped image
    data_f_4 = np.array(data_flip[:, :, -224:, :224, :])  # Crop the flipped image
    data_f_5 = np.array(data_flip[:, :, -224:, -224:, :])  # Crop the flipped image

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
    
    # Initialize the model
    device = "npu:" if torch.npu.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/16", device)
    model.eval()

    # List and sort the frames
    rgb_files = sorted(
        [f for f in os.listdir(video_dir) if f.endswith('.jpg')],
        key=lambda x: int(x.split("_")[-1].split(".")[0])
    )
    
    frame_cnt = len(rgb_files)
    if frame_cnt == 0: return

    # Compute the number of features to extract
    # For clip_size=1, num_clips = frame_cnt
    # For clip_size=8, extract features from the first frame of each eight-frame clip
    clip_size=1
    num_clips = frame_cnt // clip_size
    
    batch_size = 32 
    full_features = np.zeros((num_clips, 512), dtype=np.float16)
    
    # Advance by batch_size
    for clip_idx in range(0, num_clips, batch_size):
        batch_end = min(clip_idx + batch_size, num_clips)
        batch_inputs = []
        
        for i in range(clip_idx, batch_end):
            # Map each clip to a frame index using clip_size
            # For clip_size=5, clips 0 and 1 start at frames 0 and 5
            frame_idx = i * clip_size
            frame_path = os.path.join(video_dir, rgb_files[frame_idx])
            
            try:
                with Image.open(frame_path) as img:
                    processed = preprocess(img.convert('RGB'))
                    batch_inputs.append(processed)
            except Exception as e:
                print(f"Error at {frame_path}: {e}")
                batch_inputs.append(torch.zeros(3, 224, 224))
        
        # Run batched inference
        if batch_inputs:
            input_tensor = torch.stack(batch_inputs).to(device)
            with torch.no_grad():
                features = model.encode_image(input_tensor)
            
            # Store features in the corresponding slice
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
    
    # Check whether processing is complete
    if any(f.startswith(f"{video_name}_clip") for f in os.listdir(save_dir)):
        print(f"{video_name} has been extracted")
        return
    
    # worker_id = current_process()._identity[0] 
    # gpu_id = ((worker_id - 1) % 4) + 4  # Cycle through four GPUs starting at ID 4
    gpu_id = 4
    device = f"cuda:{gpu_id}"

    # Initialize the model
    model, preprocess = clip.load("ViT-B/16", device)
    model.eval()
    
    # List the frames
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
    batch_size = 32  # Increase the batch size for higher throughput
    frame_cnt = len(rgb_files)
    num_clips = frame_cnt // clip_size
    
    # Allocate feature storage
    full_features = [np.zeros((num_clips, 512), dtype=np.float16) for _ in range(10)]
    
    # Process one batch at a time
    for clip_idx in range(0, num_clips, batch_size):
        batch_end = min(clip_idx + batch_size, num_clips)
        current_batch_size = batch_end - clip_idx
        
        # Allocate storage for this batch
        batch_inputs = [[] for _ in range(10)]
        
        # Process each clip in the batch
        for i in range(clip_idx, batch_end):
            frame_idx = i * clip_size
            frame_path = os.path.join(video_dir, rgb_files[frame_idx])
            
            try:
                img = Image.open(frame_path).convert('RGB')
                img = img.resize((340, 256), Image.LANCZOS)
                img_np = np.array(img)
                
                # Process all ten crops
                for crop_type in range(10):
                    cropped = image_crop(img_np, crop_type)
                    processed = preprocess(Image.fromarray(cropped))
                    batch_inputs[crop_type].append(processed)
                
                del img, img_np  # Release unused memory
            except Exception as e:
                print(f"Error processing {frame_path}: {str(e)}")
                # Pad with zero vectors
                return
        
        # Convert to tensors and extract features
        for crop_type in range(10):
            if not batch_inputs[crop_type]:
                continue
                
            input_tensor = torch.stack(batch_inputs[crop_type]).to(device)
            
            with torch.no_grad():
                features = model.encode_image(input_tensor)
            
            # Store the features
            full_features[crop_type][clip_idx:batch_end] = (
                features.detach().cpu().numpy().astype(np.float16))
            
            del input_tensor, features  # Release unused GPU memory
    
    # Save the results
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