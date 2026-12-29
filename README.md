> **This is a modified version of [SimonGiebenhain/pixel3dmm](https://github.com/SimonGiebenhain/pixel3dmm)**, which makes the control videos of
> [ViDS: Video Diffusion Shader using 3D Face Tracking](https://arxiv.org/abs/2607.24124). The changes are in the branch `vids`, which starts at
> commit 8a2c211 of the original; `master` is the original without changes. The license is that of the original, CC BY-NC 4.0.
>
> - The tracker also writes `normal_orig2.mp4`: the normals of the tracked FLAME head, at its place in the original video.
> - `run_p3dmm_batch.py` runs all steps for a folder of clips, see [2.7](#27-control-videos-for-a-folder-of-clips).
> - A failed step is an error and is tried again, instead of leaving out frames that a later step needs. Finished steps are not repeated.
> - Several processes can run at the same time, and names like `001` are not read as numbers.
> - Clips of one long video can be tracked with the same head shape and camera, so that they fit together: `P3DMM_IDENTITY_FROM`, see 2.7.
> - The crop box of a face near the right or lower border does not go past the border anymore. It did by one pixel, and the crop was stretched by as much.
> - It also runs with newer versions of PyTorch, and meshes are only saved with `save_meshes=True`.

#  Pixel3DMM: Versatile Screen-Space Priors for Single-Image 3D Face Reconstruction
[**Paper**](https://arxiv.org/abs/2505.00615) | [**Video**](https://www.youtube.com/watch?v=BwxwEXJwUDc) | [**Project Page**](https://simongiebenhain.github.io/pixel3dmm/) <br>

<div style="text-align: center">
<img src="media/banner.gif" />
</div>

This repository contains the official implementation of the paper:

### Pixel3DMM: Versatile Screen-Space Priors for Single-Image 3D Face Reconstruction
[Simon Giebenhain](https://simongiebenhain.github.io/), 
[Tobias Kirschstein](https://niessnerlab.org/members/tobias_kirschstein/profile.html), 
[Martin Rünz](https://www.martinruenz.de/), 
[Lourdes Agaptio](https://scholar.google.com/citations?user=IRMX4-4AAAAJ&hl=en) and 
[Matthias Nießner](https://niessnerlab.org/members/matthias_niessner/profile.html)  



## 1. Installation 

First we need to set up a conda enviroment. Below, there are two installation options presented:

### Option A: Using `environment.yml`
> Note that this can take quite a while.
```
conda env create --file environment.yml
conda activate p3dmm 
```

### Option B: Manual Installation

```
conda create -n p3dmm python=3.9
conda activate p3dmm

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
conda install nvidia/label/cuda-11.8.0::cuda-nvcc nvidia/label/cuda-11.8.0::cuda-cccl nvidia/label/cuda-11.8.0::cuda-cudart nvidia/label/cuda-11.8.0::cuda-cudart-dev nvidia/label/cuda-11.8.0::libcusparse nvidia/label/cuda-11.8.0::libcusparse-dev nvidia/label/cuda-11.8.0::libcublas nvidia/label/cuda-11.8.0::libcublas-dev nvidia/label/cuda-11.8.0::libcurand nvidia/label/cuda-11.8.0::libcurand-dev nvidia/label/cuda-11.8.0::libcusolver nvidia/label/cuda-11.8.0::libcusolver-dev
```

```
conda env config vars set TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6+PTX"
conda deactivate 
conda activate p3dmm
```


```
pip install git+https://github.com/facebookresearch/pytorch3d.git@stable
pip install git+https://github.com/NVlabs/nvdiffrast.git

pip install -r requirements.txt
```

### 1.1. Final Installation Steps

Finally, you will need to run
```
pip instal -e .
```
to install `pixel3dmm` as a package.

As we use the FLAME 3DMM for tracking, you will need an account for the [FLAME website](https://flame.is.tue.mpg.de/).

Next, you can install all necessary preprocessing repositories and download network weights, by running
```
./install_preprocessing_pipeline.sh
```

### 1.2 Environment Paths

All paths to data / models / infernce are defined by environment variables.
For this we recommend to create a file in your home directory in `~/.config/pixel3dmm/.env` with the following content:
```
PIXEL3DMM_CODE_BASE="{/PATH/TO/THIS/REPOSITORY/}"
PIXEL3DMM_PREPROCESSED_DATA="{/WHERE/TO/STORE/PREPROCESSING/RESULTS/}"
PIXEL3DMM_TRACKING_OUTPUT="{/WHERE/TO/STORE/TRACKING/RESULTS/}"
```
Replace the `{...}` with the locations where data / models / experiments should be located on your machine.

If you do not like creating a config file in your home directory, you can instead hard-code the paths in the env.py. 
Note that using the `.config` folder can be great advantage when working with different machines, e.g. a local PC and a GPU cluster which can have their separate `.env` files.

## 2. Face Tracking

### 2.1 Preprocessing
Before running the tracking you will need to execute

```
PATH_TO_VIDEO="/path/to/video.mp4"
base_name=$(basename $PATH_TO_VIDEO)
VID_NAME="${base_name%%.*}"

python scripts/run_preprocessing.py --video_or_images_path $PATH_TO_VIDEO --vid_name $VID_NAME
````
which will perform cropping, facial landmark detection and segmentation and exectute MICA.
Here, `PATH_TO_VIDEO` can either point to an `.mp4` file, or to a folder with images.


### 2.2 Pixel3DMM Inference
Next run normal and uv-map prediction
````
python scripts/network_inference.py model.prediction_type=normals video_name=$VID_NAME
python scripts/network_inference.py model.prediction_type=uv_map video_name=$VID_NAME
````

> *Note*: You can have a look at the preprocessed result and pixel3dmm predictions in `PIXEL3DMM_PREPROCESSED_DATA/{VID_NAME}`. 


> *Note*: This script assumes square images and resizes to 512x512 before the network inference.

### 2.3 Tracking
Finally, run the tracking as such
```
python scripts/track.py video_name=$VID_NAME
```

> *Note*: When `COMPILE=True` (as per default) e.g. the PyCharm debugger won't work in compiled code segments.

> *Note*: You can overwrite the default tracking parameters in `configs/tracking.yaml` using command line arguments. 


> *Note*: It is possible to trade-off fitting fidelity against speed: 
> - increasing `early_stopping_delta` will speed up the online tracking phase, as it controls at what rate of loss-change to skip to the next frame.
> - `global_iters` controls the number of iteration of the global optimization stage.


### 2.4 Single-Image Inference

You can also run single-image FLAME fitting when providing `.jpg` or `.png` files instead of `.mp4`. 
It is suggested to use a higher value for `iters`, e.g. by calling
```
python scripts/track.py video_name=$VID_NAME iters=800
```
This is necessary since video tracking consists of two stages, the *online* and *joint* tracking stages. For single image fitting the *joint* stage is skipped.


### 2.5 Visualizations

For convenience we provide a script that shows how to correctly interpret the estimated camera paramteres in relation to the FLAME mesh.
Running
````
python scripts/viz_head_centric_cameras.py 
````
It needs the meshes of the tracking: run `scripts/track.py` with `save_meshes=True delete_preprocessing=False`.

### 2.6 Example Inference
You can run our tracker on example videos, by following the steps described in [2. Face Tracking](#2-face-tracking), and setting `PATH_TO_VIDEO="/path/to/this/repo/example_videos/ex1.mp4`.

### 2.7 Control Videos for a Folder of Clips
```
python run_p3dmm_batch.py --input_dir /path/to/clips --output_dir /path/to/control_videos
```
runs preprocessing, inference and tracking for every `.mp4` in the folder and its subfolders, and writes `<output_dir>/<clip>/normal_orig2.mp4`. 
Run it in the root of this repository, with the variables of [1.2](#12-environment-paths) set. Clips that have a control video are skipped.

- The clips need 25 fps and 18 to 1000 frames, or exactly one. Their names must be different and contain no dot except the one of `.mp4`.
- `--start` and `--end` select a part of the clips, for several processes at the same time.
- Environment variables: `P3DMM_STAGE_RETRIES` (2) and `P3DMM_STAGE_RETRY_WAIT` (60 seconds) for steps that fail, `P3DMM_OOM_RETRIES` (20) for frames that do not fit into the free GPU memory.
- A video of more than 1000 frames has to be tracked in pieces. Tracked independently, each piece gets a slightly different head shape and camera, and the head jumps where they meet. Track the first piece as usual and the others with `P3DMM_IDENTITY_FROM=/path/to/the/tracking/result/of/the/first`: they take its head shape, focal length, principal point and crop box, which are not optimized again. The folder needs `checkpoint/` and a copy of `crop_ymin_ymax_xmin_xmax.npy`, which the preprocessing writes to `PIXEL3DMM_PREPROCESSED_DATA/<clip>/`. A piece in which the face leaves this crop box fails. If the head moves around, make the box for the whole video before tracking the first piece: `python scripts/crop_box_of_video.py --video long.mp4 --out $PIXEL3DMM_PREPROCESSED_DATA/<first piece>/crop_ymin_ymax_xmin_xmax.npy`; a crop box that is already there is used. In [ViDS](https://github.com/fusheng-ji/ViDS), `scripts/data/track_long.sh` cuts, tracks and joins a long video.



## Citation

If you find our code or paper useful, please consider citing
```bibtex
@misc{giebenhain2025pixel3dmm,
title={Pixel3DMM: Versatile Screen-Space Priors for Single-Image 3D Face Reconstruction},
author={Simon Giebenhain and Tobias Kirschstein and  Martin R{\"{u}}nz and Lourdes Agapito and Matthias Nie{\ss}ner},
year={2025},
url={https://arxiv.org/abs/2505.00615},
}
```

## Contact

Contact [Simon Giebenhain](mailto:simon.giebenhain@tum.de) for questions, comments and reporting bugs, or open a GitHub Issue.


## License 
Shield: [![CC BY-NC 4.0][cc-by-nc-shield]][cc-by-nc]

This work is licensed under a
[Creative Commons Attribution-NonCommercial 4.0 International License][cc-by-nc].

[![CC BY-NC 4.0][cc-by-nc-image]][cc-by-nc]

[cc-by-nc]: https://creativecommons.org/licenses/by-nc/4.0/
[cc-by-nc-image]: https://licensebuttons.net/l/by-nc/4.0/88x31.png
[cc-by-nc-shield]: https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg
