nohup python src/SSM_OOD/UCF/ucf_train.py \
--device=0 --w_c=0 \
--train_list_sample_real='list/UCF/sample_ovd1_list/ucf_CLIP_sample_real_ovd1.csv'     \
--train-list='list/UCF/sample_ovd1_list/ucf_CLIP_rgb_ovd1.csv'  \
>ucf_woCatPos_woDsmN_woDA_woC_ovd1 2>&1 &

nohup python src/SSM_OOD/UCF/ucf_train.py \
--device=1 --w_c=0 \
--train_list_sample_real='list/UCF/sample_ovd6_list/ucf_CLIP_sample_real_ovd6.csv'     \
--train-list='list/UCF/sample_ovd6_list/ucf_CLIP_rgb_ovd6.csv'  \
>ucf_woCatPos_woDsmN_woDA_woC_ovd6 2>&1 &

nohup python src/SSM_OOD/UCF/ucf_train.py \
--device=2 --w_c=0 \
--train_list_sample_real='list/UCF/sample_ovd9_list/ucf_CLIP_sample_real_ovd9.csv'     \
--train-list='list/UCF/sample_ovd9_list/ucf_CLIP_rgb_ovd9.csv'  \
>ucf_woCatPos_woDsmN_woDA_woC_ovd9 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=3 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd1_list/msad_CLIP_sample_real_ovd1.csv'     \
--train-list='list/MSAD/sample_ovd1_list/MSAD_CLIP_WS_Train_Crop10_ovd1.csv'  \
>msad_woCatPos_woDsmN_woDA_woC_ovd1 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=4 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'     \
--train-list='list/MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv'  \
>msad_woCatPos_woDsmN_woDA_woC_ovd3 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=5 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd6_list/msad_CLIP_sample_real_ovd6.csv'     \
--train-list='list/MSAD/sample_ovd6_list/MSAD_CLIP_WS_Train_Crop10_ovd6.csv'  \
>msad_woCatPos_woDsmN_woDA_woC_ovd6 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=6 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd9_list/msad_CLIP_sample_real_ovd9.csv'     \
--train-list='list/MSAD/sample_ovd9_list/MSAD_CLIP_WS_Train_Crop10_ovd9.csv'  \
>msad_woCatPos_woDsmN_woDA_woC_ovd9 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=7 --w_c=0 \
>ub_woCatPos_woDsmN_woDA_woC_ovd 2>&1 &

nohup python src/SSM_OOD/UCF/ucf_train.py \
--device=0 --w_c=0 \
--train_list_sample_real='list/UCF/sample_ovd1_list/ucf_CLIP_sample_real_ovd1.csv'     \
--train-list='list/UCF/sample_ovd1_list/ucf_CLIP_rgb_ovd1.csv'  \
>ucf_wCatPos_woDsmN_woDA_woC_ovd1 2>&1 &

nohup python src/SSM_OOD/UCF/ucf_train.py \
--device=1 --w_c=0 \
--train_list_sample_real='list/UCF/sample_ovd6_list/ucf_CLIP_sample_real_ovd6.csv'     \
--train-list='list/UCF/sample_ovd6_list/ucf_CLIP_rgb_ovd6.csv'  \
>ucf_wCatPos_woDsmN_woDA_woC_ovd6 2>&1 &

nohup python src/SSM_OOD/UCF/ucf_train.py \
--device=2 --w_c=0 \
--train_list_sample_real='list/UCF/sample_ovd9_list/ucf_CLIP_sample_real_ovd9.csv'     \
--train-list='list/UCF/sample_ovd9_list/ucf_CLIP_rgb_ovd9.csv'  \
>ucf_wCatPos_woDsmN_woDA_woC_ovd9 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=7 --w_c=0 \
>ub_wCatPos_woDsmN_woDA_woC_ovd 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=7 --w_c=0 \
>ub_wCatPos_wDsmN_woDA_woC_ovd 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=0 --w_c=0 \
>ub_wCatPos_wDsmN_wDA_woC_ovd 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=1 \
>ub_wCatPos_wDsmN_wDA_wC_ovd 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=0 \
>ub_wCatPos_woDsmN_wDA_wC_ovd 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=1 --w_c=0 \
--train_list_sample_real='list/MSAD/msad_CLIP_sample_real_full.csv'     \
--train-list='list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  \
>msad_woCatPos_woDsmN_woDA_woC_full 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=2 --w_c=0 \
--train_list_sample_real='list/MSAD/msad_CLIP_sample_real_full.csv'     \
--train-list='list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  \
>msad_wCatPos_woDsmN_woDA_woC_full 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=3 --w_c=0 \
--train_list_sample_real='list/MSAD/msad_CLIP_sample_real_full.csv'     \
--train-list='list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  \
>msad_wCatPos_wDsmN_woDA_woC_full 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=4 --w_c=0 \
--train_list_sample_real='list/MSAD/msad_CLIP_sample_real_full.csv'     \
--train-list='list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  \
>msad_wCatPos_wDsmN_wDA_woC_full 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=5 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd1_list/msad_CLIP_sample_real_ovd1.csv'     \
--train-list='list/MSAD/sample_ovd1_list/MSAD_CLIP_WS_Train_Crop10_ovd1.csv'  \
>msad_wCatPos_woDsmN_woDA_woC_ovd1 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=6 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'     \
--train-list='list/MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv'  \
>msad_wCatPos_woDsmN_woDA_woC_ovd3 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=7 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd6_list/msad_CLIP_sample_real_ovd6.csv'     \
--train-list='list/MSAD/sample_ovd6_list/MSAD_CLIP_WS_Train_Crop10_ovd6.csv'  \
>msad_wCatPos_woDsmN_woDA_woC_ovd6 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=7 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd9_list/msad_CLIP_sample_real_ovd9.csv'     \
--train-list='list/MSAD/sample_ovd9_list/MSAD_CLIP_WS_Train_Crop10_ovd9.csv'  \
>msad_wCatPos_woDsmN_woDA_woC_ovd9 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=5 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd1_list/msad_CLIP_sample_real_ovd1.csv'     \
--train-list='list/MSAD/sample_ovd1_list/MSAD_CLIP_WS_Train_Crop10_ovd1.csv'  \
>msad_wCatPos_wDsmN_woDA_woC_ovd1 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=6 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'     \
--train-list='list/MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv'  \
>msad_wCatPos_wDsmN_woDA_woC_ovd3 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=0 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd6_list/msad_CLIP_sample_real_ovd6.csv'     \
--train-list='list/MSAD/sample_ovd6_list/MSAD_CLIP_WS_Train_Crop10_ovd6.csv'  \
>msad_wCatPos_wDsmN_woDA_woC_ovd6 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=1 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd9_list/msad_CLIP_sample_real_ovd9.csv'     \
--train-list='list/MSAD/sample_ovd9_list/MSAD_CLIP_WS_Train_Crop10_ovd9.csv'  \
>msad_wCatPos_wDsmN_woDA_woC_ovd9 2>&1 &

#####################################################################################################
nohup python src/SSM_OOD/UCF/ucf_train.py \
--device=0 --w_c=0 \
--train_list_sample_real='list/UCF/full/ucf_CLIP_samples_real_full.csv'     \
--train-list='list/UCF/full/ucf_CLIP_rgb.csv'  \
>ucf_wDsmN_wDA_woC_full 2>&1 &

nohup python src/SSM_OOD/UCF/ucf_train.py \
--device=1 --w_c=0 \
--train_list_sample_real='list/UCF/sample_ovd3_list/ucf_CLIP_sample_real_ovd3.csv'     \
--train-list='list/UCF/sample_ovd3_list/ucf_CLIP_rgb_ovd3.csv'  \
>ucf_wDsmN_wDA_woC_ovd3 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=2 --w_c=0 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_wDsmN_wDA_woC_full 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=3 --w_c=0 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_wDsmN_wDA_woC_ovd3 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=4 --w_c=0 \
--train_list_sample_real='list/MSAD/msad_CLIP_sample_real_full.csv'     \
--train-list='list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  \
>msad_wDsmN_wDA_woC_full 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=5 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'     \
--train-list='list/MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv'  \
>msad_wDsmN_wDA_woC_ovd3 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=6 --w_c=0 \
>ub_wDsmN_wDA_woC_ovd 2>&1 &

#####################################################################################################
nohup python src/SSM_OOD/XD/xd_train.py \
--device=7 --w_c=0 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_wDsmN_woDA_woC_full 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --w_c=0 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_wDsmN_woDA_woC_ovd3 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=1 --w_c=0 \
--train_list_sample_real='list/MSAD/msad_CLIP_sample_real_full.csv'     \
--train-list='list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  \
>msad_wDsmN_woDA_woC_full 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=2 --w_c=0 \
--train_list_sample_real='list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'     \
--train-list='list/MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv'  \
>msad_wDsmN_woDA_woC_ovd3 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=3 --w_c=0 \
>ub_wDsmN_woDA_woC_ovd 2>&1 &

#####################################################################################################
nohup python src/SSM_OOD/XD/xd_train.py \
--device=4 --w_c=0 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_woDsmN_wDA_woC_full 2>&1 &

nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=5 --w_c=0 \
--train_list_sample_real='list/MSAD/msad_CLIP_sample_real_full.csv'     \
--train-list='list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  \
>msad_woDsmN_wDA_woC_full 2>&1 &

nohup python src/SSM_OOD/UB/ub_train.py \
--device=6 --w_c=0 \
>ub_woDsmN_wDA_woC_ovd 2>&1 &

#####################################################################################################
nohup python src/SSM_OOD/MSAD/msad_train.py \
--device=4 \
--train_list_sample_real='list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'     \
--train-list='list/MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv'  \
>msad_wDsmN_wDA_wC_ovd3 2>&1 &