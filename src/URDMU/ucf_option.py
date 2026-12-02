import argparse
from random import seed


descript = 'Pytorch Implementation of UR-DMU'
parser = argparse.ArgumentParser(description = descript)
parser.add_argument('--device', default=0, type=int)
parser.add_argument('--output_path', type = str, default = 'outputs/')
parser.add_argument('--root_dir', type = str, default = 'outputs/')
parser.add_argument('--modal', type = str, default = 'rgb',choices = ["rgb,flow,both"])
parser.add_argument('--model_name', default='URDMU')
parser.add_argument('--lr', type = int, default = 2e-5, help = 'learning rates for steps(list form)')
parser.add_argument('--num_workers', type = int, default = 0)
parser.add_argument('--num_segments', type = int, default = 32)
parser.add_argument('--seed', type = int, default = 234, help = 'random seed (-1 for no manual seed)')
parser.add_argument('--model_file', type = str, default = "trans_{}.pkl".format(seed), help = 'the path of pre-trained model file')
parser.add_argument('--debug', action = 'store_true')
parser.add_argument('--max-epoch', default=10, type=int)
parser.add_argument('--input_size', default=512, type=int)
parser.add_argument('--visual_length', default=256, type=int)


parser.add_argument('--checkpoint_path', default='save_checkpoints/')
parser.add_argument('--batch-size', default=64, type=int)
parser.add_argument('--train-list', default='list/UCF/full/ucf_CLIP_rgb.csv')
parser.add_argument('--test-list', default='list/UCF/full/ucf_CLIP_rgbtest.csv')
parser.add_argument('--gt-path', default='list/UCF/full/gt_ucf.npy')
parser.add_argument('--gt-segment-path', default='list/UCF/gt_segment_ucf.npy')
parser.add_argument('--gt-label-path', default='list/UCF/gt_label_ucf.npy')
parser.add_argument('--log_path', type=str, default='myTrain_logs/', help='location of train logs')
parser.add_argument('--tensorboard_path', type=str, default='runs/', help='location of train logs')

parser.add_argument('--scheduler-rate', default=0.1)
parser.add_argument('--scheduler-milestones', default=[4, 8])