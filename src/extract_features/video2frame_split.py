import argparse
import sys
import os
import os.path as osp
import glob
from multiprocessing import Pool
import time
import cv2
from functools import partial

def dump_frames(vid_item, out_dir):
    full_path, vid_path, vid_id = vid_item
    print(vid_path)
    print(full_path)
    vid_name = vid_path.split("/")
    
    end_tag = vid_name[-1].split('.')[-1]

    # option
    out_full_path = osp.join(out_dir, vid_name[-2], vid_name[-1].replace(f".{end_tag}",""))
    # out_full_path = osp.join(out_dir, vid_name[-1].replace(f".{end_tag}",""))

    # out_full_path = osp.join("UCF_Crime_Frames", vid_name[0],vid_name[1].replace(".mp4",""))
    # out_full_path = osp.join(out_dir, vid_name[-2],vid_name[-1].replace(".avi",""))
    
    # Read the video frame count
    vr = cv2.VideoCapture(full_path)
    videolen = int(vr.get(cv2.CAP_PROP_FRAME_COUNT))
    vr.release()

    # Count extracted frames in the output directory
    if os.path.exists(out_full_path):
        frame_files = [f for f in os.listdir(out_full_path) if f.endswith('.jpg')]
        if len(frame_files) == videolen and videolen > 0:
            print(f'Skip {vid_path}, already extracted ({videolen} frames).')
            return True
        else:
            print(f'Frame count mismatch or not extracted, re-extracting {vid_path} ({len(frame_files)}/{videolen})')
    
    if not os.path.exists(out_full_path):
        os.makedirs(out_full_path)
   
    vr = cv2.VideoCapture(full_path)
    videolen = int(vr.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in range(videolen):
        ret, frame = vr.read()
        if ret == False:
            continue
        # img = frame[:, :, ::-1]
        img = frame
        # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if img is not None:
            cv2.imwrite('{}/img_{:08d}.jpg'.format(out_full_path, i + 1), img)
        else:
            print('[Warning] length inconsistent!'
                  'Early stop with {} out of {} frames'.format(i + 1, videolen))
            break
    print('full_path={} vid_name={} num_frames={} dump_frames done'.format(full_path, vid_name, videolen))
    sys.stdout.flush()
    return True


def parse_args():
    parser = argparse.ArgumentParser(description='extract optical flows')
    parser.add_argument('--src_dir',default="/home/ma-user/work/datasets/UBNormal/ubnormal", type=str)
    parser.add_argument('--out_dir',default="/home/ma-user/work/datasets/UBNormal/frames",type=str)
    parser.add_argument('--level', type=int,
                        choices=[1, 2],
                        default=2)
    parser.add_argument('--num_worker', type=int, default=8)
    parser.add_argument("--out_format", type=str, default='dir',
                        choices=['dir', 'zip'], help='output format')
    parser.add_argument("--ext", type=str, default='mp4',
                        choices=['avi', 'mp4'], help='video file extensions')
    parser.add_argument("--resume", action='store_true', default=False,
                        help='resume optical flow extraction '
                        'instead of overwriting')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    if not osp.isdir(args.out_dir):
        print('Creating folder: {}'.format(args.out_dir))
        os.makedirs(args.out_dir)
    if args.level == 2:
        classes = os.listdir(args.src_dir)
        for classname in classes:
            classname = classname.split('.')[0]
            new_dir = osp.join(args.out_dir, classname)
            if not osp.isdir(new_dir):
                print('Creating folder: {}'.format(new_dir))
                os.makedirs(new_dir)

    print('Reading videos from folder: ', args.src_dir)
    print('Extension of videos: ', args.ext)
    print("args.src_dir:",args.src_dir)
    if args.level == 2:
        fullpath_list = glob.glob(args.src_dir + '/*/*')
        done_fullpath_list = glob.glob(args.out_dir + '/*/*')
    elif args.level == 1:
        fullpath_list = glob.glob(args.src_dir + '/*' )
        done_fullpath_list = glob.glob(args.out_dir + '/*')
    print('Total number of videos found: ', len(fullpath_list))
    if args.resume:
        fullpath_list = set(fullpath_list).difference(set(done_fullpath_list))
        fullpath_list = list(fullpath_list)
        print('Resuming. number of videos to be done: ', len(fullpath_list))

    if args.level == 2:
        # vid_list = list(map(lambda p: osp.join('/'.join(p.split('/')[-2:])), fullpath_list))
        vid_list = [
                    '/'.join(p.split('/')[-2:])
                    for p in fullpath_list
                    if p.lower().endswith(f'.{args.ext}')
                ]
    elif args.level == 1:
        # vid_list = list(map(lambda p: p.split('/')[-1], fullpath_list))
        vid_list = [
                    p.split('/')[-1]
                    for p in fullpath_list
                    if p.lower().endswith(f'.{args.ext}')
                ]
    
    fullpath_list = [p for p in fullpath_list if p.endswith(f'.{args.ext}')]
    # ipdb.set_trace()
    begin_time = time.time()
    pool = Pool(24)
    pool.map(partial(dump_frames, out_dir=args.out_dir), zip(fullpath_list, vid_list, range(len(vid_list))))
    # for item in zip(fullpath_list, vid_list, range(len(vid_list))):
    #     dump_frames(item, args.out_dir)  # Process one video at a time for debugging
    print('cost:', time.time()-begin_time)
