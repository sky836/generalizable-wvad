import argparse
from random import seed

descript = 'Pytorch Implementation of UR-DMU'
parser = argparse.ArgumentParser(description = descript)
parser.add_argument('--device', default=7, type=int)
parser.add_argument('--output_path', type = str, default = 'outputs/')
parser.add_argument('--root_dir', type = str, default = 'outputs/')
parser.add_argument('--modal', type = str, default = 'rgb',choices = ["rgb,flow,both"])
parser.add_argument('--model_name', default='URDMU')
parser.add_argument('--lr', type = int, default = 4e-5, help = 'learning rates for steps(list form)')
parser.add_argument('--batch_size', type = int, default = 64)
parser.add_argument('--num_workers', type = int, default = 0)
parser.add_argument('--num_segments', type = int, default = 32)
parser.add_argument('--seed', type = int, default = 234, help = 'random seed (-1 for no manual seed)')
parser.add_argument('--model_file', type = str, default = "trans_{}.pkl".format(seed), help = 'the path of pre-trained model file')
parser.add_argument('--debug', action = 'store_true')
parser.add_argument('--max-epoch', default=10, type=int)
parser.add_argument('--visual_width', default=512, type=int)
parser.add_argument('--visual_length', default=350, type=int)

parser.add_argument('--use-checkpoint', default=False, type=bool)
parser.add_argument('--checkpoint_path', default='save_checkpoints/')
parser.add_argument('--batch-size', default=64, type=int)
parser.add_argument('--train-list', default='list/UBNormal/ub_CLIP_train.csv')
parser.add_argument('--val-list', default='list/UBNormal/ub_CLIP_val.csv')
parser.add_argument('--test-list', default='list/UBNormal/ub_CLIP_test.csv')
parser.add_argument('--gt-test-path', default='list/UBNormal/gt_ub_test.npy')
parser.add_argument('--gt-val-path', default='list/UBNormal/gt_ub_val.npy')
parser.add_argument('--log_path', type=str, default='myTrain_logs/', help='location of train logs')
parser.add_argument('--tensorboard_path', type=str, default='runs/', help='location of train logs')

parser.add_argument('--scheduler-rate', default=0.1)
parser.add_argument('--scheduler-milestones', default=[4, 8])