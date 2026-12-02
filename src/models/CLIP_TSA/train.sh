#!/bin/bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/src

nohup python src/models/model_train.py \
--dataset='UCF' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 \
--train_list_sample_noisy='list/UCF/full/ucf_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/UCF/full/ucf_CLIP_samples_real_full.csv'     \
--train_list='list/UCF/full/ucf_CLIP_rgb.csv'  \
--test_list='list/UCF/full/ucf_CLIP_rgbtest.csv'   \
--gt_path='list/UCF/full/gt_ucf.npy'  >clip_tsa_ucf_full2 2>&1 &

nohup python src/models/model_train.py \
--dataset='XD' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 \
--train_list_sample_noisy='list/XD/full/xd_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train_list='list/XD/full/xd_CLIP_rgb.csv'  \
--test_list='list/XD/full/xd_CLIP_rgbtest.csv'   \
--gt_path='list/XD/full/gt.npy'  >clip_tsa_xd_full 2>&1 &

nohup python src/models/model_train.py \
--dataset='MSAD' --model_name='clip_tsa' --device=5 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug \
--train_list_sample_real='list/MSAD/msad_CLIP_sample_real_full.csv'     \
--train_list='list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  \
--test_list='list/MSAD/MSAD_CLIP_WS_Test_Crop10.csv'   \
--gt_path='list/MSAD/gt_msad.npy'  >clip_tsa_msad_full_wD 2>&1 &

nohup src/models/model_train.py \
--dataset='UB' --model_name='clip_tsa' --device=1 --clip_len=1 --lr=4e-5 --batch_size=64 \
--train_list_sample_real='list/UBNormal/ub_CLIP_sample_real.csv'     \
--train_list='list/UBNormal/ub_CLIP_train.csv'  \
--test_list='list/UBNormal/ub_CLIP_test.csv'   \
--gt_path='list/UBNormal/gt_ub_test.npy'  >clip_tsa_ub_full 2>&1 &

nohup python src/models/model_train.py \
--dataset='UCF' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_noisy='list/UCF/full/ucf_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/UCF/sample_ovd1_list/ucf_CLIP_sample_real_ovd1.csv'     \
--train_list='list/UCF/sample_ovd1_list/ucf_CLIP_rgb_ovd1.csv'  \
--test_list='list/UCF/full/ucf_CLIP_rgbtest.csv'   \
--gt_path='list/UCF/full/gt_ucf.npy'  >clip_tsa_ucf_ovd1 2>&1 &

nohup python src/models/model_train.py \
--dataset='UCF' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_noisy='list/UCF/full/ucf_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/UCF/sample_ovd3_list/ucf_CLIP_sample_real_ovd3.csv'     \
--train_list='list/UCF/sample_ovd3_list/ucf_CLIP_rgb_ovd3.csv'  \
--test_list='list/UCF/full/ucf_CLIP_rgbtest.csv'   \
--gt_path='list/UCF/full/gt_ucf.npy'  >clip_tsa_ucf_ovd3_wD 2>&1 &

nohup python src/models/model_train.py \
--dataset='UCF' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64  --data_aug=True \
--train_list_sample_noisy='list/UCF/full/ucf_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/UCF/sample_ovd6_list/ucf_CLIP_sample_real_ovd6.csv'     \
--train_list='list/UCF/sample_ovd6_list/ucf_CLIP_rgb_ovd6.csv'  \
--test_list='list/UCF/full/ucf_CLIP_rgbtest.csv'   \
--gt_path='list/UCF/full/gt_ucf.npy'  >clip_tsa_ucf_ovd6 2>&1 &

nohup python src/models/model_train.py \
--dataset='UCF' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_noisy='list/UCF/full/ucf_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/UCF/sample_ovd9_list/ucf_CLIP_sample_real_ovd9.csv'     \
--train_list='list/UCF/sample_ovd9_list/ucf_CLIP_rgb_ovd9.csv'  \
--test_list='list/UCF/full/ucf_CLIP_rgbtest.csv'   \
--gt_path='list/UCF/full/gt_ucf.npy'  >clip_tsa_ucf_ovd9 2>&1 &

nohup python src/models/model_train.py \
--dataset='XD' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_noisy='list/XD/full/xd_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/XD/sample_ovd1_list/xd_CLIP_sample_real_ovd1.csv'     \
--train_list='list/XD/sample_ovd1_list/xd_CLIP_rgbtest_ovd1.csv'  \
--test_list='list/XD/full/xd_CLIP_rgbtest.csv'   \
--gt_path='list/XD/full/gt.npy'  >clip_tsa_xd_ovd1 2>&1 &

nohup python src/models/model_train.py \
--dataset='XD' --model_name='clip_tsa' --device=1 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_noisy='list/XD/full/xd_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/XD/sample_ovd2_list/xd_CLIP_sample_real_ovd2.csv'     \
--train_list='list/XD/sample_ovd2_list/xd_CLIP_rgbtest_ovd2.csv'  \
--test_list='list/XD/full/xd_CLIP_rgbtest.csv'   \
--gt_path='list/XD/full/gt.npy'  >clip_tsa_xd_ovd2_wD 2>&1 &

nohup python src/models/model_train.py \
--dataset='XD' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_noisy='list/XD/full/xd_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train_list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
--test_list='list/XD/full/xd_CLIP_rgbtest.csv'   \
--gt_path='list/XD/full/gt.npy'  >clip_tsa_xd_ovd3 2>&1 &

nohup python src/models/model_train.py \
--dataset='XD' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True 
--train_list_sample_noisy='list/XD/full/xd_CLIP_samples_noisy_full.csv'   \
--train_list_sample_real='list/XD/sample_ovd4_list/xd_CLIP_sample_real_ovd4.csv'     \
--train_list='list/XD/sample_ovd4_list/xd_CLIP_rgbtest_ovd4.csv'  \
--test_list='list/XD/full/xd_CLIP_rgbtest.csv'   \
--gt_path='list/XD/full/gt.npy'  >clip_tsa_xd_ovd4 2>&1 &

nohup python src/models/model_train.py \
--dataset='MSAD' --model_name='clip_tsa' --device=0 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_real='list/MSAD/sample_ovd1_list/msad_CLIP_sample_real_ovd1.csv'     \
--train_list='list/MSAD/sample_ovd1_list/MSAD_CLIP_WS_Train_Crop10_ovd1.csv'  \
--test_list='list/MSAD/MSAD_CLIP_WS_Test_Crop10.csv'   \
--gt_path='list/MSAD/gt_msad.npy'  >clip_tsa_msad_ovd1 2>&1 &

nohup python src/models/model_train.py \
--dataset='MSAD' --model_name='clip_tsa' --device=2 --clip_len=16 --lr=4e-5 --batch_size=64  \
--data_aug --gen_ratio=0.1 \
--train_list_sample_real='list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'     \
--train_list='list/MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv'  \
--test_list='list/MSAD/MSAD_CLIP_WS_Test_Crop10.csv'   \
--gt_path='list/MSAD/gt_msad.npy'  >clip_tsa_msad_ovd3_wD_gR0_1_ms1 2>&1 &

nohup python src/models/model_train.py \
--dataset='MSAD' --model_name='clip_tsa' --device=2 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_real='list/MSAD/sample_ovd6_list/msad_CLIP_sample_real_ovd6.csv'     \
--train_list='list/MSAD/sample_ovd6_list/MSAD_CLIP_WS_Train_Crop10_ovd6.csv'  \
--test_list='list/MSAD/MSAD_CLIP_WS_Test_Crop10.csv'   \
--gt_path='list/MSAD/gt_msad.npy'  >clip_tsa_msad_ovd6 2>&1 &

nohup python src/models/model_train.py \
--dataset='MSAD' --model_name='clip_tsa' --device=7 --clip_len=16 --lr=4e-5 --batch_size=64 --data_aug=True \
--train_list_sample_real='list/MSAD/sample_ovd9_list/msad_CLIP_sample_real_ovd9.csv'     \
--train_list='list/MSAD/sample_ovd9_list/MSAD_CLIP_WS_Train_Crop10_ovd9.csv'  \
--test_list='list/MSAD/MSAD_CLIP_WS_Test_Crop10.csv'   \
--gt_path='list/MSAD/gt_msad.npy'  >clip_tsa_msad_ovd9 2>&1 &