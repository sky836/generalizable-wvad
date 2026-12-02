import argparse

parser = argparse.ArgumentParser(description='UCF')
parser.add_argument('--seed', default=12, type=int)
parser.add_argument('--device', default=1, type=int)

# datasets
parser.add_argument('--dataset', default='UCF', type=str, help='[UCF, XD, MSAD, UB]')
parser.add_argument('--nums_anomaly', default=13, type=int)
parser.add_argument('--clip_len', default=16, type=int)
parser.add_argument('--visual_length', default=256, type=int)
parser.add_argument('--visual_width', default=512, type=int)    

# traing params
parser.add_argument('--model_name', default='plovad', help='[clip_tsa, ifs_vad, plovad, rtfm, tpwng, urdmu, vadclip]')
parser.add_argument('--batch_size', default=64, type=int)
parser.add_argument('--train_list_sample_real', default='list/UCF/full/ucf_CLIP_samples_real_full.csv', type=str)
parser.add_argument('--train_list', default='list/UCF/full/ucf_clip_train_test.csv', type=str)
parser.add_argument('--test_list', default='list/UCF/full/ucf_CLIP_rgbtest.csv', type=str)
parser.add_argument('--gt_path', default='list/UCF/full/gt_ucf.npy', type=str)
parser.add_argument('--gt-segment-path', default='list/UCF/gt_segment_ucf.npy', type=str)
parser.add_argument('--gt-label-path', default='list/UCF/gt_label_ucf.npy', type=str)
parser.add_argument('--tensorboard_path', type=str, default='runs/', help='location of train logs')
parser.add_argument('--checkpoint_path', default='save_checkpoints/')
parser.add_argument('--max_epoch', default=10, type=int)
parser.add_argument('--lr', default=4e-5, type=float)
parser.add_argument('--wd', default=1e-2, type=float)
parser.add_argument('--scheduler-rate', default=0.1)
parser.add_argument('--scheduler_milestones', default=[11])

# SSM_OOD special 
parser.add_argument('--data_aug', default=False, action='store_true')
parser.add_argument('--gen_ratio', default=0.1, type=float)

# CLIP-TSA special 
parser.add_argument('--k', type=float, default=0.95, help="0 <= k <= 1")
parser.add_argument('--num_samples', type=int, default=100)
parser.add_argument('--visual', default='vit', help='vit, i3d, c3d')

# PLOVAD special 
parser.add_argument('--token_feat', default='src/models/PLOVAD/list/ucf/ucf-prompt_1_not16_859.npy', type=str)
parser.add_argument('--clslist', default='src/models/PLOVAD/list/prompt/ucf_cls.txt', type=str)
parser.add_argument('--cls_hidden', type=int, default=128)
parser.add_argument('--head_num', type=int, default=4)
parser.add_argument('--dropout_gat', default=0.6, type=float)
parser.add_argument('--gamma', default=0.6, type=float)
parser.add_argument('--bias', default=0.2, type=float)
parser.add_argument('--lamda', default=1, type=float)
parser.add_argument('--std_init', default=0.01, type=float)
parser.add_argument('--alpha', default=0.1, type=float)
parser.add_argument('--mask_rate', default=0.55, type=float)
parser.add_argument('--temp', default=0.09, type=float)
parser.add_argument('--has_feature_input', default=True, type=bool)
parser.add_argument('--temporal', default=True, type=bool)
parser.add_argument('--preprompt', default=False, type=bool)
parser.add_argument('--fixed_prompt', default=False, type=bool)
parser.add_argument('--prefix', type=int, default=16)
parser.add_argument('--postfix', type=int, default=16)

# VADCLIP special
parser.add_argument('--attn-window', default=8, type=int)
parser.add_argument('--prompt-prefix', default=10, type=int)
parser.add_argument('--prompt-postfix', default=10, type=int)
parser.add_argument('--embed-dim', default=512, type=int) 
parser.add_argument('--visual-head', default=1, type=int)
parser.add_argument('--visual-layers', default=2, type=int)

# URDMU special
parser.add_argument('--a_nums', default=60, type=int)
parser.add_argument('--n_nums', default=60, type=int)

# RAGOVD special
parser.add_argument('--save_train_list', default='list/UCF/full/ucf_clip_train_RAG.csv', type=str)


