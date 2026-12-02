# Towards Generalizable Weakly Supervised Video Anomaly Detection via Distribution-Aware Pretraining and Feature Synthesis

This repository contains the implementation and open-set protocol lists for the paper. The implementation uses denoising score matching for distribution-aware pretraining, multi-scale annealed Langevin dynamics (MS-ALD) for feature synthesis, and a normality prior for weakly supervised detection.

## Open-set splits

| Dataset | Numbers of seen anomaly classes | Training lists | Evaluation list |
| --- | --- | --- | --- |
| UCF-Crime | 1, 3, 6, 9 | [UCF](list/UCF/) | [UCF-Crime test](list/UCF/full/ucf_CLIP_rgbtest.csv) |
| XD-Violence | 1, 2, 3, 4 | [XD](list/XD/) | [XD-Violence test](list/XD/full/xd_CLIP_rgbtest.csv) |
| MSAD | 1, 3, 6, 9 | [MSAD](list/MSAD/) | [MSAD test](list/MSAD/MSAD_CLIP_WS_Test_Crop10.csv) |

The `sample_ovd{k}_list` directories contain the training lists for the 12 splits. Each list pairs source CLIP feature paths with video-level labels. The listed anomaly classes are the seen classes for that split. The evaluation list is shared across the splits of each dataset. UBnormal uses its standard benchmark protocol, with lists under [list/UBNormal](list/UBNormal/).

## Running the implementation

The training entry points are under [src/SSM_OOD](src/SSM_OOD/). Run them from the repository root in an environment with PyTorch and the dependencies imported by the corresponding training script. The original runs used Ascend NPUs and `torch_npu`.

Update the `path` column in the train and test CSVs to point to your local CLIP features. Supply the normal score checkpoint with `--path_n`. For training with synthesized features, pass the generated feature manifest with `--train_list_sample_real`. The [pretraining and sampling code](src/SSM_OOD/pretrain_ncsn/) contains the score-model and synthesis implementation. The repository includes split metadata and evaluation labels. Video files, feature arrays, and model checkpoints must be prepared separately.
