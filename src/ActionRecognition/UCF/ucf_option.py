import argparse

parser = argparse.ArgumentParser(description='AR')
parser.add_argument('--model_name', default='AR')
parser.add_argument('--seed', default=4, type=int)
parser.add_argument('--device', default=0, type=int)

parser.add_argument('--embed-dim', default=512, type=int)
parser.add_argument('--visual-length', default=256, type=int)
parser.add_argument('--visual-width', default=512, type=int)    
parser.add_argument('--visual-head', default=1, type=int)
parser.add_argument('--visual-layers', default=2, type=int)
parser.add_argument('--attn-window', default=8, type=int)
parser.add_argument('--drop_out', default=0.1, type=float)
parser.add_argument('--nums_cls', default=14, type=float)

parser.add_argument('--max_epoch', default=10, type=int)
parser.add_argument('--batch-size', default=64, type=int)

parser.add_argument('--checkpoint_path', default='save_checkpoints/')
parser.add_argument('--train-list', default='list/UCF/ucf_CLIP_rgb.csv')
parser.add_argument('--test-list', default='list/UCF/ucf_CLIP_rgbtest.csv')
parser.add_argument('--gt-path', default='list/UCF/gt_ucf.npy')
parser.add_argument('--gt-segment-path', default='list/UCF/gt_segment_ucf.npy')
parser.add_argument('--gt-label-path', default='list/UCF/gt_label_ucf.npy')
parser.add_argument('--log_path', type=str, default='myTrain_logs/', help='location of train logs')
parser.add_argument('--tensorboard_path', type=str, default='runs/', help='location of train logs')

parser.add_argument('--lr', default=0.01)
parser.add_argument('--wd', default=1e-2)
parser.add_argument('--max_norm', default=10000)
parser.add_argument('--scheduler-rate', default=0.1)
parser.add_argument('--scheduler_milestones', default=[4, 8])