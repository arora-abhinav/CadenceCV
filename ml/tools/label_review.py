#Pulls out every hand labelled strike where the labelled foot ISNT the front foot under RTMPose (at a real strike the
#striking foot is always the front one), and saves the frame with both legs drawn so the label can be checked by eye.
#Those strikes were labelled against YOLO keypoints, so most of them are probably on the wrong leg (YOLO had the legs
#swapped on that frame) - but the call on whether to change the label is mine, this only finds them.
#
#Writes ml/weights/label_review/<video>_f<frame>_<label>.png + review.csv (video, frame, labelled side, ankle gap)
#Usage: python ml/tools/label_review.py [--videos instavid_7 instavid_17 ...]
import os
import sys
import csv
import json
import argparse
import cv2
import numpy as np

#repo root worked out from where this file sits, so the code runs from any checkout (server, docker), not just my laptop
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ml/src"))
sys.path.insert(0, os.path.join(ROOT, "ml"))
from utils.pose_backend import extract_pose_cached
from build_lstm_features import video_features, SIDE_MAP, STRIKE_PATH

OUT_DIR = os.path.join(ROOT, "ml/weights/label_review")
#slot pairs (left, right) in the 21 layout
KNEE, ANKLE, TOE, HEEL = (13, 14), (15, 16), (17, 18), (19, 20)
LEFT_COL, RIGHT_COL = (255, 0, 0), (0, 140, 255)   #BGR: blue = RTMPose's LEFT leg, orange = RIGHT


def draw(img, px, text):
    for side, col in ((0, LEFT_COL), (1, RIGHT_COL)):
        chain = [KNEE[side], ANKLE[side], HEEL[side], TOE[side]]
        for a, b in zip(chain, chain[1:]):
            cv2.line(img, tuple(int(v) for v in px[a]), tuple(int(v) for v in px[b]), col, 3)
        for j in chain:
            cv2.circle(img, tuple(int(v) for v in px[j]), 7, col, -1)
    cv2.putText(img, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(img, "blue = left   orange = right", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def main(only):
    labels = json.load(open(STRIKE_PATH))
    videos = {os.path.splitext(v)[0]: v for v in os.listdir(os.path.join(ROOT, "Videos"))
              if v.lower().endswith((".mp4", ".mov"))}
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for name in sorted({s["video"] for s in labels}):
        if only and name not in only:
            continue
        r = extract_pose_cached(videos[name], "rtmpose")
        valid = r["Valid Frames"]
        norm = np.asarray(r["Normalised Keypoints"], dtype=float).reshape(len(valid), 21, 2)
        px = np.asarray(r["Non-Normalised Keypoints"], dtype=float)
        #same feature code the LSTM training data comes from, so "in front" means exactly what it means there
        lookup = {(f["frame"], f["side"]): f["ankle_x_dist"] for f in video_features(norm, valid, name)}
        idx = {f: i for i, f in enumerate(valid)}
        bad = [s for s in labels if s["video"] == name and lookup.get((s["frame"], SIDE_MAP[s["side"]]), 0) <= 0]
        if not bad:
            continue
        cap = cv2.VideoCapture(os.path.join(ROOT, "Videos", videos[name]))
        for s in bad:
            gap = lookup.get((s["frame"], SIDE_MAP[s["side"]]))
            rows.append([name, s["frame"], s["side"], gap])
            cap.set(cv2.CAP_PROP_POS_FRAMES, s["frame"])
            ok, img = cap.read()
            if ok and s["frame"] in idx:
                text = f"{name} frame {s['frame']}  LABEL: {s['side']} strike"
                cv2.imwrite(os.path.join(OUT_DIR, f"{name}_f{s['frame']:04d}_{s['side']}.png"), draw(img, px[idx[s['frame']]], text))
        cap.release()
        print(f"{name:14s} {len(bad)} strikes with the labelled foot behind")

    with open(os.path.join(OUT_DIR, "review.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "frame", "labelled_side", "ankle_x_dist (<=0 = labelled foot behind)"])
        w.writerows(rows)
    print(f"{len(rows)} strikes to check -> {OUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=None)
    main(set(ap.parse_args().videos or []))
