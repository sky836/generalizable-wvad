nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --w_c=0 \
--train_list_sample_real='list/XD/sample_ovd2_list/xd_CLIP_sample_real_ovd2.csv'     \
--train-list='list/XD/sample_ovd2_list/xd_CLIP_rgbtest_ovd2.csv'  \
>xd_woDsmN_woDA_woC_ovd2 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=1 --w_c=0 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_woDsmN_woDA_woC_ovd3_2 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=4 --w_c=0 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_woDsmN_woDA_woC_full_2 2>&1 &

######################################Parameters-margin###################################################
nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --margin=0.001 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_m0_001 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=1 --margin=0.01 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_m0_01 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=2 --margin=0.1 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_m0_1 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=3 --margin=1 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_m1 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=4 --margin=5 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_m5 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=5 --margin=10 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_m10 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=6 --margin=15 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_m15 2>&1 &
####
nohup python src/SSM_OOD/XD/xd_train.py \
--device=4 --margin=0.001 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_m0_001 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=5 --margin=0.01 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_m0_01 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=6 --margin=0.1 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_m0_1 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=7 --margin=1 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_m1 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --margin=5 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_m5 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=1 --margin=10 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_m10 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --margin=15 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_m15 2>&1 &

######################################Parameters-w_c###################################################
nohup python src/SSM_OOD/XD/xd_train.py \
--device=7 --w_c=1e-1 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_lamata1e_1 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --w_c=1e-2 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_lamata1e_2 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --w_c=2e-3 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_lamata2e_3 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=1 --w_c=1e-3 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_lamata1e_3 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=2 --w_c=3e-4 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_lamata3e_4 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=3 --w_c=1e-4 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_lamata1e_4 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --w_c=1e-1 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_lamata1e_1 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=1 --w_c=1e-2 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_lamata1e_2 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=2 --w_c=2e-3 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_lamata2e_3 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=3 --w_c=1e-3 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_lamata1e_3 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=4 --w_c=3e-4 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_lamata3e_4 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=5 --w_c=1e-4 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_lamata1e_4 2>&1 &

######################################Parameters-rank###################################################
nohup python src/SSM_OOD/XD/xd_train.py \
--device=6 --r=2 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_r2 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=1 --r=4 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_r4 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=2 --r=8 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_r8 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=1 --r=16 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_r16 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=2 --r=32 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_r32 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=3 --r=64 \
--train_list_sample_real='list/XD/full/xd_CLIP_samples_real_full.csv'     \
--train-list='list/XD/full/xd_CLIP_rgb.csv'  \
>xd_full_r64 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=4 --r=2 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_r2 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=5 --r=4 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_r4 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=6 --r=8 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_r8 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=7 --r=16 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_r16 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=0 --r=32 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_r32 2>&1 &

nohup python src/SSM_OOD/XD/xd_train.py \
--device=1 --r=64 \
--train_list_sample_real='list/XD/sample_ovd3_list/xd_CLIP_sample_real_ovd3.csv'     \
--train-list='list/XD/sample_ovd3_list/xd_CLIP_rgbtest_ovd3.csv'  \
>xd_ovd3_r64 2>&1 &


