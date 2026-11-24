#Shared pose -> bbox normalised keypoints step. This used to live inside svm_inference.py, but the LSTM inference
#needs the exact same keypoints and importing svm_inference runs the whole SVM pipeline (and its prompts) on import.
#The actual pose model now lives in pose_backend.py (RTMPose or the old YOLO), this file just caches + side corrects
import os
import sys
import pickle
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "inference"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
#single-function left/right correction - clean, mostly-consistent keypoints so the temporal features arent
#poisoned by the pose model flickering legs (a flip = a giant fake velocity spike in the per-leg FootNet features)
from side_correction import correct_side, correct_side_auto

#The anchor click used to be required because YOLO swapped legs on up to 43% of frames and its naming was basically a
#coin flip. RTMPose barely swaps (0-3%) and its majority naming matched the hand labels on Video18 at 100% of strikes,
#and never needed renaming on any labelled training video. So the viterbi + majority naming (correct_side_auto) is the
#default now and theres no window to click through. Flip this back on if a video comes out with its legs backwards
ANCHOR_CLICK = False
from utils.pose_backend import extract_pose, POSE_BACKEND


def obtain_normalised_keypoints(video_dir, backend=POSE_BACKEND):
    #kept as a thin wrapper so nothing that imported it breaks
    return extract_pose(video_dir, backend)


#Runs the pose model + the side correction once per video and caches it, since pose extraction is slow and the side
#correction used to need the user to mark an anchor frame (now optional, see ANCHOR_CLICK). Same flow svm_inference.py had at module level.
#The video path is saved in the cache now too - the old cache had no idea which video it came from, so pointing
#it at a new video would silently reuse the old video's keypoints
#The cache also remembers which pose model made it. Without that an RTMPose run would happily load an old YOLO cache
#(same video path) and nobody would notice. Caches from before the backend key existed are all YOLO
def load_corrected_keypoints(video_dir, kpts_path, backend=POSE_BACKEND, anchor_click=None):
    anchor_click = ANCHOR_CLICK if anchor_click is None else anchor_click
    side_mode = "anchor" if anchor_click else "auto"
    if os.path.isfile(kpts_path):
        with open(kpts_path, "rb") as file:
            results = pickle.load(file)
        #Caches made before this change have no "Video" key, those are trusted as is (same as before)
        #caches from before the side mode key were all anchor clicked, theyre still fine to reuse as anchor
        if (results.get("Video", video_dir) == video_dir and results.get("Backend", "yolo") == backend
                and results.get("Side Correction", "anchor") == side_mode):
            return results

    results = obtain_normalised_keypoints(video_dir, backend)
    valid_frames = results["Valid Frames"]
    bbox = results["Bounding Boxes"]
    #correct the pose model's flickering left/right BEFORE saving (you mark the anchor). the FootNet temporal features
    #are built from these coords, and a flip = a huge fake velocity spike - correcting kills that noise.
    normalised = np.array(results["Normalised Keypoints"]).reshape(len(valid_frames), 21, 2)
    if anchor_click:
        corrected = correct_side(video_dir, bbox, normalised)                  # (n, 21, 2)
    else:
        corrected, swapped = correct_side_auto(normalised)
        print(f"side correction (auto): flipped {int(swapped.sum())}/{len(swapped)} frames")
    results["Normalised Keypoints"] = corrected.reshape(len(valid_frames), -1).tolist()
    #re-derive the pixel keypoints from the corrected normalised ones so the visualiser stays in sync
    bbox_arr = np.array(bbox)
    xy1 = bbox_arr[:, None, :2]; wh = bbox_arr[:, None, 2:] - bbox_arr[:, None, :2]
    results["Non-Normalised Keypoints"] = torch.tensor(xy1 + corrected * wh)
    results["Video"] = video_dir
    results["Backend"] = backend
    results["Side Correction"] = side_mode
    with open(kpts_path, "wb") as file:
        pickle.dump(results, file)
    return results
