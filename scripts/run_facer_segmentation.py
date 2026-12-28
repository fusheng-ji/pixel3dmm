import os
import sys
import time
import traceback

from math import ceil

import PIL.Image
import torch
import distinctipy
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import facer
import tyro

from pixel3dmm import env_paths

colors = distinctipy.get_colors(22, rng=0)


def viz_results(img, seq_classes, n_classes, suppress_plot = False):

    seg_img = np.zeros([img.shape[-2], img.shape[-1], 3])
    #distinctipy.color_swatch(colors)
    bad_indices = [
        0,  # background,
        1,  # neck
        # 2, skin
        3,  # cloth
        4,  # ear_r (images-space r)
        5,  # ear_l
        # 6 brow_r
        # 7 brow_l
        # 8,  # eye_r
        # 9,  # eye_l
        # 10 noise
        # 11 mouth
        # 12 lower_lip
        # 13 upper_lip
        14,  # hair,
        # 15, glasses
        16,  # ??
        17,  # earring_r
        18,  # ?
    ]
    bad_indices = []

    for i in range(n_classes):
        if i not in bad_indices:
            seg_img[seq_classes[0, :, :] == i] = np.array(colors[i])*255

    if not suppress_plot:
        plt.imshow(seg_img.astype(np.uint(8)))
        plt.show()
    return Image.fromarray(seg_img.astype(np.uint8))

def get_color_seg(img, seq_classes, n_classes):

    seg_img = np.zeros([img.shape[-2], img.shape[-1], 3])
    colors = distinctipy.get_colors(n_classes+1, rng=0)
    #distinctipy.color_swatch(colors)
    bad_indices = [
        0,  # background,
        1,  # neck
        # 2, skin
        3,  # cloth
        4,  # ear_r (images-space r)
        5,  # ear_l
        # 6 brow_r
        # 7 brow_l
        # 8,  # eye_r
        # 9,  # eye_l
        # 10 noise
        # 11 mouth
        # 12 lower_lip
        # 13 upper_lip
        14,  # hair,
        # 15, glasses
        16,  # ??
        17,  # earring_r
        18,  # ?
    ]

    for i in range(n_classes):
        if i not in bad_indices:
            seg_img[seq_classes[0, :, :] == i] = np.array(colors[i])*255


    return Image.fromarray(seg_img.astype(np.uint8))


def crop_gt_img(img, seq_classes, n_classes):

    seg_img = np.zeros([img.shape[-2], img.shape[-1], 3])
    colors = distinctipy.get_colors(n_classes+1, rng=0)
    #distinctipy.color_swatch(colors)
    bad_indices = [
        0,  # background,
        1,  # neck
        # 2, skin
        3,  # cloth
        4, #ear_r (images-space r)
        5, #ear_l
        # 6 brow_r
        # 7 brow_l
        #8,  # eye_r
        #9,  # eye_l
        # 10 noise
        # 11 mouth
        # 12 lower_lip
        # 13 upper_lip
        14,  # hair,
        # 15, glasses
        16,  # ??
        17,  # earring_r
        18,  # ?
    ]

    for i in range(n_classes):
        if i in bad_indices:
            img[seq_classes[0, :, :] == i] = 0


    #plt.imshow(img.astype(np.uint(8)))
    #plt.show()
    return img.astype(np.uint8)


device = 'cuda' if torch.cuda.is_available() else 'cpu'



OOM_RETRIES = int(os.environ.get('P3DMM_OOM_RETRIES', '20'))


def _is_oom(ex):
    # OutOfMemoryError of torch, failed cudaMalloc ("CUDA error: out of memory") or cuBLAS handle,
    # also inside of an error of TorchScript
    msg = str(ex)
    return isinstance(ex, torch.cuda.OutOfMemoryError) or 'out of memory' in msg or 'CUBLAS_STATUS_ALLOC_FAILED' in msg


face_detector = facer.face_detector('retinaface/mobilenet', device=device)
face_parser = facer.face_parser('farl/celebm/448', device=device)  # optional "farl/lapa/448"


def main(video_name : str):


    out = f'{env_paths.PREPROCESSED_DATA}/{video_name}'
    out_seg = f'{out}/seg_og/'
    out_seg_annot = f'{out}/seg_non_crop_annotations/'
    os.makedirs(out_seg, exist_ok=True)
    os.makedirs(out_seg_annot, exist_ok=True)
    folder = f'{out}/cropped/'  # '/home/giebenhain/GTA/data_kinect/color/'





    frames = [f for f in os.listdir(folder) if f.endswith('.png') or f.endswith('.jpg')]

    frames.sort()

    if len(os.listdir(out_seg)) == len(frames):
        print(f'''
                        <<<<<<<< ALREADY COMPLETED SEGMENTATION FOR {video_name}, SKIPPING >>>>>>>>
                        ''')
        return

    # Frame by frame. Without free GPU memory, the same frame is tried again after a pause (P3DMM_OOM_RETRIES times)
    # instead of being skipped: network_inference and tracking fail if a single frame is missing in seg_og.
    # Frames that exist are skipped. The exit code is not 0 if frames are missing at the end, which stops the clip.
    no_face = []
    for file in frames:
        frame = file[:-4]
        if os.path.exists(f'{out_seg}/{frame}.png'):
            continue
        img = Image.open(f'{folder}/{file}')#.resize((512, 512))
        for attempt in range(OOM_RETRIES + 1):
            try:
                image_batch = facer.hwc2bchw(torch.from_numpy(np.array(img)[..., :3])).to(device=device)  # image: 1 x 3 x h x w
                with torch.inference_mode():
                    faces = face_detector(image_batch)
                    torch.cuda.empty_cache()
                    if faces['image_ids'].numel() == 0:
                        # no face found: face_parser would raise an IndexError
                        no_face.append(frame)
                        break
                    faces = face_parser(image_batch, faces, bbox_scale_factor=1.25)
                    torch.cuda.empty_cache()

                seg_logits = faces['seg']['logits']
                back_ground = torch.all(seg_logits == 0, dim=1, keepdim=True).detach().squeeze(1).cpu().numpy()
                seg_probs = seg_logits.softmax(dim=1)  # nfaces x nclasses x h x w
                seg_classes = seg_probs.argmax(dim=1).detach().cpu().numpy().astype(np.uint8)
                seg_classes[back_ground] = seg_probs.shape[1] + 1

                # only the first of several faces (an IndexError at the second one had the same effect before)
                _iidx = 0
                iidx = faces['image_ids'][_iidx].item()
                try:
                    I_color = viz_results(image_batch[iidx:iidx+1], seq_classes=seg_classes[_iidx:_iidx+1], n_classes=seg_probs.shape[1] + 1, suppress_plot=True)
                    I_color.save(f'{out_seg_annot}/color_{frame}.png')
                except Exception as ex:
                    pass
                I = Image.fromarray(seg_classes[_iidx])
                I.save(f'{out_seg}/{frame}.png')
                torch.cuda.empty_cache()
                break
            except Exception as exx:
                if _is_oom(exx) and attempt < OOM_RETRIES:
                    faces = seg_logits = seg_probs = image_batch = None
                    torch.cuda.empty_cache()
                    wait = min(5 * (attempt + 1), 30)
                    print(f'[facer] {video_name} {frame}: no free GPU memory, trying again in {wait} s ({attempt + 1}/{OOM_RETRIES})', flush=True)
                    time.sleep(wait)
                    continue
                traceback.print_exc()
                break

    missing = [f[:-4] for f in frames if not os.path.exists(f'{out_seg}/{f[:-4]}.png')]
    if missing:
        print(f'[facer] {video_name}: {len(missing)} of {len(frames)} frames without a segmentation'
              f' ({len(no_face)} without a face): {missing[:10]}', file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == '__main__':

    tyro.cli(main)

