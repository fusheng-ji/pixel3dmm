"""The crop box that a whole video would get as one clip, so that the head stays inside when it is tracked in pieces (see P3DMM_IDENTITY_FROM in the README).

    python scripts/crop_box_of_video.py --video <video>.mp4 --out $PIXEL3DMM_PREPROCESSED_DATA/<first piece>/crop_ymin_ymax_xmin_xmax.npy

The preprocessing uses a crop box that is already there. The other pieces get it from the tracking result of the first.
"""
import os
import sys

import cv2
import numpy as np
import torch
import tyro

from pixel3dmm import env_paths
sys.path.append(f'{env_paths.CODE_BASE}/src/pixel3dmm/preprocessing/PIPNet/FaceBoxesV2/')
from pixel3dmm.preprocessing.pipnet_utils import FaceBoxesDetector, detect_face, get_cstm_crop, static_faces


def main(video: str, out: str):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detector = FaceBoxesDetector('FaceBoxes', f'{env_paths.CODE_BASE}/src/pixel3dmm/preprocessing/PIPNet/FaceBoxesV2/weights/FaceBoxesV2.pth',
                                 torch.cuda.is_available(), device)
    reader, faces = cv2.VideoCapture(video), []
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        try:
            faces.append(detect_face(detector, frame))
        except ValueError as error:
            raise SystemExit(f"{video}, frame {len(faces)}: {error}")
        picture = frame
    if not faces:
        raise SystemExit(f"{video}: no frames")
    box = get_cstm_crop(picture, *static_faces(faces))[1:]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    partial = f"{out}.partial.npy"
    np.save(partial, np.array(box))
    os.replace(partial, out)
    print(f"[cropping] {video}: rows {box[0]} to {box[1]}, columns {box[2]} to {box[3]} for all {len(faces)} frames", flush=True)


if __name__ == '__main__':
    tyro.cli(main)
