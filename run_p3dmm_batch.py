import os
import argparse
import cv2
import numpy as np
import torch
from PIL import Image
from glob import glob
from pathlib import Path
from environs import Env
import json
import shutil
import subprocess
import sys
import time

# How often a failed stage is tried again, and the seconds in between. Most failures are a GPU without free memory that other jobs use as well
STAGE_RETRIES = int(os.environ.get('P3DMM_STAGE_RETRIES', '2'))
STAGE_RETRY_WAIT = int(os.environ.get('P3DMM_STAGE_RETRY_WAIT', '60'))


def run_stage(vid_name, stage, cmd):
    """Runs a stage as a subprocess in the root of the code, again after a pause if it fails. False if it still fails."""
    for attempt in range(STAGE_RETRIES + 1):
        returncode = subprocess.run(cmd).returncode
        if returncode == 0:
            return True
        print(f"[p3dmm] {vid_name}: {stage} failed (exit code {returncode}, attempt {attempt + 1} of {STAGE_RETRIES + 1})", flush=True)
        if attempt < STAGE_RETRIES:
            time.sleep(STAGE_RETRY_WAIT)
    return False

paths = []
def gather_video_paths(input_dir, output_dir, overwrite=False):
    for video in sorted(os.listdir(input_dir)):
        if video.endswith(".mp4"):
            video_input = os.path.join(input_dir, video)
            video_output = os.path.join(output_dir, video.split('.')[0])
            if not overwrite and os.path.exists( os.path.join(video_output, 'normal_orig2.mp4') ):
                continue
            paths.append([video_input, video_output])
        elif os.path.isdir(os.path.join(input_dir, video)):
            gather_video_paths(os.path.join(input_dir, video), os.path.join(output_dir, video), overwrite=overwrite)    

def p3dmm_track_video(videopath, outdir, overwrite=False, nersemble=False):
    os.makedirs(outdir, exist_ok=True)
    if nersemble: 
        # nersemble
        path_list = videopath.split('/')
        VID_NAME = '_'.join([ path_list[-5], path_list[-3], path_list[-1][:-4] ])
    else:
        base_name=os.path.basename(videopath)
        VID_NAME=base_name.split('.')[0]
    p3dmm_preprocess_dir = os.path.join(PIXEL3DMM_PREPROCESSED_DATA, VID_NAME)
    p3dmm_result_dir = os.path.join(PIXEL3DMM_TRACKING_OUTPUT, VID_NAME+ "_nV1_noPho_uv2000.0_n1000.0")
    if True:
        if not os.path.exists(f"{outdir}/normal_orig2.mp4"):
            print(f"{p3dmm_result_dir}/normal_orig2.mp4", os.path.exists(f"{p3dmm_result_dir}/normal_orig2.mp4") )
            if not os.path.exists( f"{p3dmm_result_dir}/normal_orig2.mp4"):
                print(f"start pixel3dmm {VID_NAME}...", flush=True)
                # a clip stops at the first stage that fails, because the later ones need its output;
                # the preprocessed frames stay, so that the next run only adds the missing ones
                py = sys.executable
                name = f"video_name={json.dumps(VID_NAME)}"  # in quotes: OmegaConf would read 001 as the number 1, 2024_05_01 as 20240501
                stages = [
                    ("preprocessing", [py, "scripts/run_preprocessing.py", "--video_or_images_path", videopath, "--vid_name", VID_NAME]),
                    ("network_inference normals", [py, "scripts/network_inference.py", "model.prediction_type=normals", name]),
                    ("network_inference uv_map", [py, "scripts/network_inference.py", "model.prediction_type=uv_map", name]),
                    ("track", [py, "scripts/track.py", name]),
                ]
                for stage, cmd in stages:
                    if not run_stage(VID_NAME, stage, cmd):
                        print(f"[p3dmm] {VID_NAME}: {stage} failed, clip skipped", flush=True)
                        return False
            else:
                print(f"Skipping {VID_NAME}, already finished pixel3dmm tracking.")

            if not os.path.exists(f"{p3dmm_result_dir}/normal_orig2.mp4"):
                print(f"[p3dmm] {VID_NAME}: tracking has ended without {p3dmm_result_dir}/normal_orig2.mp4", flush=True)
                return False
            # gets its name when it is complete: a clip with this file counts as finished
            shutil.copy(f"{p3dmm_result_dir}/normal_orig2.mp4", f"{outdir}/normal_orig2.partial.mp4")
            os.replace(f"{outdir}/normal_orig2.partial.mp4", f"{outdir}/normal_orig2.mp4")
            print(f"[p3dmm] {VID_NAME}: done", flush=True)
        else:
            print(f"Skipping {VID_NAME}, already processed normal_orig2 video exists in {outdir}.")
        return True
    else:    
        if os.path.exists(f"{outdir}/normal_orig2.mp4"):
            print(f"rerun {VID_NAME}, render pixel3dmm tracking.") 
            os.system(f"python scripts/run_preprocessing.py --video_or_images_path {video_path} --vid_name {VID_NAME}")
            os.system(f"python scripts/network_inference.py model.prediction_type=normals video_name={VID_NAME}")
            os.system(f"python scripts/network_inference.py model.prediction_type=uv_map video_name={VID_NAME}")
            os.system(f"python scripts/track.py video_name={VID_NAME}")
            os.system(f"rm -rf {p3dmm_preprocess_dir}") 
            print(f"rerun {VID_NAME}, copy pixel3dmm tracking.")
            os.system("cp {}/normal_orig2.mp4 {}/".format(p3dmm_result_dir, outdir))
if __name__ == "__main__":    
    # vfhq test
    # vfhq train
    #
    env = Env(expand_vars=True)
    env_file_path = Path(f"{Path.home()}/.config/pixel3dmm/.env")
    if env_file_path.exists():
        env.read_env(str(env_file_path), recurse=False)
    PIXEL3DMM_PREPROCESSED_DATA=env("PIXEL3DMM_PREPROCESSED_DATA") 
    PIXEL3DMM_TRACKING_OUTPUT=env("PIXEL3DMM_TRACKING_OUTPUT") 
    print("pixel3dmm preprocess data path:", PIXEL3DMM_PREPROCESSED_DATA)
    print("pixel3dmm tracking output path:", PIXEL3DMM_TRACKING_OUTPUT)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_num_workers", type=int, default=100)
    parser.add_argument("--input_dir", type=str, required=True)  
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=157000)
    parser.add_argument("--nersemble", action='store_true', default=False, help="if nersemble")
    parser.add_argument("--overwrite", action='store_true', default=False, help="Overwrite existing files")
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    start = args.start
    end = args.end
    overwrite = args.overwrite 
    nersemble = args.nersemble
    
    gather_video_paths(input_dir, output_dir, overwrite=overwrite)
    print(f"Found {len(paths)} videos to process from {input_dir} to {output_dir}.")
    
    failed = []
    for i, (video_path, out_dir) in enumerate(paths[start:end]):
        if p3dmm_track_video(video_path, out_dir, overwrite, nersemble) is False:
            failed.append(video_path)
    print(f"[p3dmm] {len(paths[start:end])} clips in this worker, {len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)
        
# test 
# python run_p3dmm_batch.py --input_dir $input_dir --output_dir $output_dir --start 0 --end 100 --overwrite

# train
# python run_p3dmm_batch.py --input_dir $input_dir --output_dir $output_dir --start 0 --end 100 --overwrite