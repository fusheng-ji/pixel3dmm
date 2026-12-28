import os
import subprocess
import sys

import tyro

from pixel3dmm import env_paths


def main(video_or_images_path: str, vid_name: str):
    py = sys.executable
    code_base = env_paths.CODE_BASE
    scripts_dir = os.path.join(code_base, 'scripts')
    mica_dir = os.path.join(code_base, 'src', 'pixel3dmm', 'preprocessing', 'MICA')

    subprocess.run(
        [
            py,
            'run_cropping.py',
            '--video-or-images-path',
            video_or_images_path,
            '--vid-name',
            vid_name,
        ],
        cwd=scripts_dir,
        check=True,
    )

    # MICA writes the input of ArcFace to demo/arcface/<frame>.npy in the code folder and reads it again.
    # Workers that run at the same time would read each other's faces: one folder per clip instead
    subprocess.run(
        [py, 'demo.py', '-video_name', vid_name,
         '-a', os.path.join(env_paths.PREPROCESSED_DATA, vid_name, 'mica_arcface')],
        cwd=mica_dir,
        check=True,
    )

    subprocess.run(
        [py, 'run_facer_segmentation.py', '--video-name', vid_name],
        cwd=scripts_dir,
        check=True,
    )


if __name__ == '__main__':
    tyro.cli(main)
