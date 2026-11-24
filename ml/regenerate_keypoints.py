#Step 6a of the RTMPose swap: rerun every video in Videos/ through a pose model and write the per-frame keypoints in
#the EXACT format ml/data/frame_by_frame_keypoint_data.json already uses: a flat list of
#{"Frame": int, "Keypoints": 21x[x, y] (bbox normalised), "video": "Video9.MOV"} (video name WITH its extension).
#The hand labels in strikefoot_data.json are frame numbers so they dont need redoing, only the keypoints do.
#
#Raw keypoints only (no side correction) - same as the YOLO file. build_lstm_features.py does the rest.
#Each video is cached as soon as its done (pose_backend.extract_pose_cached), so if this dies halfway just rerun it
#and it picks up where it stopped. ~6 fps with CoreML -> all 34 videos is ~50 min.
#
#Usage: python ml/regenerate_keypoints.py          (writes into ml/data/, overwriting the current keypoint file)
import os
import sys
import json
import time
import argparse

#repo root worked out from where this file sits, so the code runs from any checkout (server, docker), not just my laptop
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml/src"))
from utils.pose_backend import extract_pose_cached
from utils.numpy_encoder import NumpyEncoder

VIDEO_EXTS = (".mp4", ".mov")


def main(backend, out_dir, videos):
    os.makedirs(out_dir, exist_ok=True)
    keypoint_rows, extra_rows = [], []
    t_all = time.time()
    for i, video in enumerate(videos, 1):
        t = time.time()
        res = extract_pose_cached(video, backend, progress=True)
        n = len(res["Valid Frames"])
        print(f"[{i}/{len(videos)}] {video}: {n} frames with a runner ({time.time() - t:.0f}s)", flush=True)
        for j, frame in enumerate(res["Valid Frames"]):
            kpts = res["Normalised Keypoints"][j]
            #back to 21 x [x, y], the flat 42 list is just how pose_backend hands it over
            keypoint_rows.append({"Frame": frame, "Keypoints": [kpts[k:k + 2] for k in range(0, 42, 2)], "video": video})
            #bbox + confidences in their own file so the main file stays byte for byte the old format
            extra = {"Frame": frame, "video": video, "Bbox": res["Bounding Boxes"][j]}
            if "Scores" in res:
                extra["Scores"] = res["Scores"][j]
            extra_rows.append(extra)

    with open(os.path.join(out_dir, "frame_by_frame_keypoint_data.json"), "w") as f:
        json.dump(keypoint_rows, f, cls=NumpyEncoder)
    with open(os.path.join(out_dir, "frame_by_frame_bbox_and_scores.json"), "w") as f:
        json.dump(extra_rows, f, cls=NumpyEncoder)
    print(f"wrote {len(keypoint_rows)} frames across {len(videos)} videos to {out_dir} ({(time.time() - t_all) / 60:.1f} min)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["rtmpose"], default="rtmpose")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "ml/data"))
    ap.add_argument("--videos", nargs="+", default=None, help="file names inside Videos/, defaults to all of them")
    a = ap.parse_args()
    videos = a.videos or sorted(v for v in os.listdir(os.path.join(ROOT, "Videos")) if v.lower().endswith(VIDEO_EXTS))
    main(a.backend, a.out_dir, videos)
