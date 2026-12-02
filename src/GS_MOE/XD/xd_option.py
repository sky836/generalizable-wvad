import argparse

parser = argparse.ArgumentParser(description='MOME')
parser.add_argument('--seed', default=6, type=int)
parser.add_argument('--device', default=0, type=int)

parser.add_argument('--embed-dim', default=512, type=int)
parser.add_argument('--visual-length', default=256, type=int)
parser.add_argument('--visual-width', default=512, type=int)
parser.add_argument('--visual-head', default=1, type=int)
parser.add_argument('--visual-layers', default=2, type=int)
parser.add_argument('--attn-window', default=8, type=int)
parser.add_argument('--nums_exprts', default=7, type=int) 

parser.add_argument('--nums_memory', default=60, type=int)
parser.add_argument('--capacity_factor', default=1, type=float)
parser.add_argument('--balance_control', default=0, type=float)
parser.add_argument('--drop_out', default=0.1, type=float)

parser.add_argument('--model-path', default='model/model_xd.pth')
parser.add_argument('--model_name', default='MOME')
parser.add_argument('--use-checkpoint', default=False, type=bool)
parser.add_argument('--checkpoint-path', default='save_checkpoints/')
parser.add_argument('--batch-size', default=64, type=int)
parser.add_argument('--train-list', default='list/XD/xd_CLIP_rgb.csv')
parser.add_argument('--test-list', default='list/XD/xd_CLIP_rgbtest.csv')
parser.add_argument('--gt-path', default='list/XD/gt.npy')
parser.add_argument('--gt-segment-path', default='list/XD/gt_segment.npy')
parser.add_argument('--gt-label-path', default='list/XD/gt_label.npy')
parser.add_argument('--log_path', type=str, default='myTrain_logs/', help='location of train logs')
parser.add_argument('--tensorboard_path', type=str, default='runs/', help='location of train logs')

parser.add_argument('--max-epoch', default=10, type=int)
parser.add_argument('--lr', default=2e-5, type=float)  # default 4e-5
parser.add_argument('--wd', default=1e-2, type=float)
parser.add_argument('--step', default=1)
parser.add_argument('--warmup_steps', default=200)
parser.add_argument('--scheduler-rate', default=0.1)
parser.add_argument('--scheduler-milestones', default=[16])

parser.add_argument('--sigma', default=0.1)
parser.add_argument('--lamta', default=0.9)