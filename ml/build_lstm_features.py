#Step 6b of the RTMPose swap: per-frame keypoints -> the LSTM's training features. This is archive/extract_normalised_data.py
#brought back + pointed at a data folder, so the exact same compute_all_metrics call builds the features no matter which
#pose model made the keypoints. Also does what extract_side_corrected_data.py (now archive/yolo/) did (optional viterbi side correction).
#
#Reads  <data-dir>/frame_by_frame_keypoint_data.json   (from regenerate_keypoints.py)
#       ml/data/strikefoot_data.json                     (the hand labels, shared by every backend)
#Writes <data-dir>/normalised_frame_by_frame_data[_side_corrected].json   (features for every frame + side)
#       <data-dir>/normalised_strikefoot_data[_side_corrected].json       (labels joined onto those features)
#
#Leg naming: the L/R in strikefoot_data.json were labelled against YOLO's naming. A different pose model can easily
#call a whole video's legs the other way round, which would put every label on the wrong leg. So per video, whichever
#naming puts the LABELLED foot in front at more of its strikes wins (at a strike the striking foot is the front one).
#This only ever flips a WHOLE video, never single frames. Strikes the chosen naming still disagrees with get counted -
#theyre the ones most likely labelled on a frame where YOLO had the legs swapped.
#
#Usage: python ml/build_lstm_features.py [--side-correct]      (reads + writes ml/data/)
import os
import sys
import json
import argparse
import numpy as np

#repo root worked out from where this file sits, so the code runs from any checkout (server, docker), not just my laptop
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml/src"))
sys.path.insert(0, os.path.join(ROOT, "ml/src/inference"))
from utils.obtain_metrics import compute_all_metrics
from utils.numpy_encoder import NumpyEncoder
from side_correction import correct_side_auto, FLIP_IDX

STRIKE_PATH = os.path.join(ROOT, "ml/data/strikefoot_data.json")
#strikefoot_data uses L/R, the normalised frame data uses left/right
SIDE_MAP = {"L": "left", "R": "right"}


def video_features(kpts, real_frames, v):
    #compute_all_metrics does numpy indexing (arr[:, 0]) so each coord list has to be an (N, 2) array.
    #Keypoint indices follow the COCO layout (5/6 shoulders, 11-16 hips/knees/ankles)
    coords = {
        "left_ankle_coords": kpts[:, 15],
        "right_ankle_coords": kpts[:, 16],
        "left_hip_coords": kpts[:, 11],
        "right_hip_coords": kpts[:, 12],
        "left_knee_coords": kpts[:, 13],
        "right_knee_coords": kpts[:, 14],
        "left_shoulder_coords": kpts[:, 5],
        "right_shoulder_coords": kpts[:, 6],
        #Positional indices 0..N-1 - compute_all_metrics uses these to index the arrays above
        "frames": list(range(len(kpts))),
    }
    results = compute_all_metrics(coords=coords)
    for r in results:
        #Mapping the positional index back to the real frame number so this stays joinable with strikefoot_data
        r["frame"] = real_frames[r["frame"]]
        r["video"] = v
    return results


def labelled_foot_in_front(results, strikes):
    #ankle_x_dist > 0 means "this foot is ahead in the direction of travel". Counts how many labelled strikes have
    #the labelled leg in front (same function as archive/yolo/extract_side_corrected_data.py)
    lookup = {(r["frame"], r["side"]): r["ankle_x_dist"] for r in results}
    return sum(lookup.get((s["frame"], SIDE_MAP[s["side"]]), 0) > 0 for s in strikes)


def main(data_dir, side_correct):
    with open(os.path.join(data_dir, "frame_by_frame_keypoint_data.json")) as f:
        data = json.load(f)
    with open(STRIKE_PATH) as f:
        strikefoot_data = json.load(f)

    #Grouping every frame entry by video (extension stripped off the name, the labels use bare names)
    v_dict = {}
    for x in data:
        v_dict.setdefault(os.path.splitext(x["video"])[0], []).append(x)

    all_results = []
    total_agree = total_strikes = 0
    for v in sorted(v_dict):
        #Sorting by frame so the velocities (np.gradient) are computed on sequential frames
        entries = sorted(v_dict[v], key=lambda e: e["Frame"])
        real_frames = [e["Frame"] for e in entries]
        kpts = np.array([e["Keypoints"] for e in entries], dtype=float)
        n_swapped = 0
        if side_correct:
            kpts, swapped = correct_side_auto(kpts)
            n_swapped = int(swapped.sum())

        results = video_features(kpts, real_frames, v)
        strikes = [s for s in strikefoot_data if s["video"] == v]
        msg = ""
        if strikes:
            flipped_results = video_features(kpts[:, FLIP_IDX, :], real_frames, v)
            agree, agree_flipped = labelled_foot_in_front(results, strikes), labelled_foot_in_front(flipped_results, strikes)
            if agree_flipped > agree:
                results = flipped_results
            best = max(agree, agree_flipped)
            total_agree += best
            total_strikes += len(strikes)
            msg = (f" | labelled foot in front {best}/{len(strikes)} ({best / len(strikes) * 100:.0f}%)"
                   f"{' (legs renamed)' if agree_flipped > agree else ''}")
        print(f"{v:14s} {len(entries):5d} frames{f' | viterbi flipped {n_swapped}' if side_correct else ''}{msg}")
        all_results.extend(results)

    if total_strikes:
        print(f"\nlabel agreement overall: {total_agree}/{total_strikes} ({total_agree / total_strikes * 100:.1f}%) of labelled strikes have the labelled foot in front")

    suffix = "_side_corrected" if side_correct else ""
    with open(os.path.join(data_dir, f"normalised_frame_by_frame_data{suffix}.json"), "w") as f:
        json.dump(all_results, f, indent=4, cls=NumpyEncoder)
    print(f"Wrote {len(all_results)} rows across {len(v_dict)} videos")

    #joining the features onto the labelled strikes. The labels themselves (frame, side, u_frame) dont change
    feature_keys = [k for k in all_results[0] if k not in ("video", "frame", "side")]
    lookup = {(r["video"], r["frame"], r["side"]): r for r in all_results}
    normalised_strikefoot, missed = [], 0
    for strike in strikefoot_data:
        match = lookup.get((strike["video"], strike["frame"], SIDE_MAP.get(strike["side"])))
        #No row for this strike = the pose model didnt find the runner on that frame, skip it
        if match is None:
            missed += 1
            continue
        new_row = dict(strike)
        for k in feature_keys:
            new_row[k] = match[k]
        normalised_strikefoot.append(new_row)

    with open(os.path.join(data_dir, f"normalised_strikefoot_data{suffix}.json"), "w") as f:
        json.dump(normalised_strikefoot, f, indent=4, cls=NumpyEncoder)
    print(f"Wrote {len(normalised_strikefoot)} strikes ({missed} had no keypoint match)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "ml/data"))
    ap.add_argument("--side-correct", action="store_true", help="run correct_side_auto (viterbi) before building features")
    a = ap.parse_args()
    main(a.data_dir, a.side_correct)
