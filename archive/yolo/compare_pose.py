#Step 4 of the RTMPose swap: is RTMPose actually a better POSE MODEL than the finetuned YOLO? Judged on the raw
#keypoints only, no LSTM and no metric code in the way. Everything is on UNCORRECTED keypoints (no viterbi, no anchor
#click) since the whole point is seeing how much each model flickers on its own.
#
#What it reports per video, per backend:
# 1) leg swap rate  - how many frames the viterbi side corrector would have to flip + how many separate swap stretches.
#                     this is the big one, YOLO's leg swaps are half the reason for switching
# 2) GT leg agreement (Video18 only) - at each hand labelled strike, is the leg the model CALLS the striking leg actually
#                     the foot in front? A model that names legs consistently sits near 100% (or near 0% = consistently
#                     backwards, which is still fine). Anything near 50% = its basically guessing which leg is which
# 3) foot length stability - heel->big toe distance / shin length is physically constant in a side view, so the less it
#                     wobbles (coefficient of variation) the more trustworthy the heel/toe points are
# 4) jitter         - frame to frame acceleration of ankles/heels/toes (per shin length). Lower = steadier velocity features
# 5) detection rate - % of frames the runner was found in
#
#Raw extractions are cached (pose_backend.extract_pose_cached) so re-running the report doesnt re-run the models
import os
import sys
import json
import argparse
import cv2
import numpy as np

#(archived with YOLO. Was ml/tools/compare_pose.py. YOLO runs through yolo_pose.py next to this, its raw cache +
#this report's output live in archive/yolo/weights/)
import pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/Users/abhinavarora/Desktop/CadenceCV/ml/src")
sys.path.insert(0, "/Users/abhinavarora/Desktop/CadenceCV/ml/src/inference")
sys.path.insert(0, HERE)
from utils.pose_backend import extract_pose_cached, ROOT
from side_correction import _viterbi_swaps

OUT_DIR = os.path.join(HERE, "weights/pose_compare")
YOLO_CACHE = os.path.join(HERE, "weights/raw_pose_cache")
GT_PATH = os.path.join(ROOT, "ml/data/video18_gait_labels.json")
#Video18 has the hand labelled ground truth. instavid_13 is a held out test video, Video17 another treadmill clip,
#Video14.MOV checks the .MOV rotation + frame numbering still line up
DEFAULT_VIDEOS = ["Video18.mp4", "Video17.mp4", "instavid_13.mp4", "Video14.MOV"]
BACKENDS = ["yolo", "rtmpose"]

#slot pairs (left, right) in the shared 21 layout
KNEE, ANKLE, TOE, HEEL = (13, 14), (15, 16), (17, 18), (19, 20)
LEFT_COL, RIGHT_COL = (255, 0, 0), (0, 140, 255)   #BGR: blue = whatever the model calls LEFT, orange = RIGHT


def raw_pose(video, backend):
    print(f"{backend} on {video} ...", flush=True)
    if backend == "rtmpose":
        return extract_pose_cached(video, backend)
    path = os.path.join(YOLO_CACHE, f"raw_yolo_{os.path.splitext(video)[0]}.pkl")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    from yolo_pose import extract_pose_yolo
    res = extract_pose_yolo(os.path.join(ROOT, "Videos", video))
    res["Non-Normalised Keypoints"] = np.asarray(res["Non-Normalised Keypoints"])
    os.makedirs(YOLO_CACHE, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return res


def load_gt():
    #{"L": {frame: "d"/"u"}, "R": {...}} -> [(frame, leg)] for the strikes only
    raw = json.load(open(GT_PATH))
    return sorted((int(f), leg) for leg in ("L", "R") for f, ev in raw[leg].items() if ev == "d")


def swap_stats(norm):
    swapped = _viterbi_swaps(norm)
    #the viterbi only knows RELATIVE flips, so whichever state is the minority is the "swapped" one
    if swapped.mean() > 0.5:
        swapped = ~swapped
    segments = int(np.sum(np.diff(np.r_[0, swapped.astype(int)]) == 1))
    return float(swapped.mean()), segments


def travel_direction(px):
    #same trunk lean trick compute_all_metrics uses: shoulders sit ahead of the hips in the direction of travel
    shoulder_x = (px[:, 5, 0] + px[:, 6, 0]) / 2
    hip_x = (px[:, 11, 0] + px[:, 12, 0]) / 2
    return 1 if np.median(shoulder_x - hip_x) > 0 else -1


def gt_leg_agreement(px, valid, gt):
    #at a real strike the striking foot is the one IN FRONT. So: does the model's "left ankle" sit in front exactly
    #when the hand label says the LEFT foot struck?
    d = travel_direction(px)
    idx = {f: i for i, f in enumerate(valid)}
    hits = [((leg == "L") == (d * (px[idx[f], ANKLE[0], 0] - px[idx[f], ANKLE[1], 0]) > 0)) for f, leg in gt if f in idx]
    return float(np.mean(hits)), len(hits)


def foot_length_cv(px):
    out = []
    for side in (0, 1):
        foot = np.linalg.norm(px[:, HEEL[side]] - px[:, TOE[side]], axis=1)
        shin = np.linalg.norm(px[:, KNEE[side]] - px[:, ANKLE[side]], axis=1)
        ratio = foot / np.maximum(shin, 1e-6)
        q1, med, q3 = np.percentile(ratio, [25, 50, 75])
        #plain CV gets wrecked by a few garbage frames, so the IQR/median version is reported next to it
        out.append((ratio.std() / ratio.mean(), (q3 - q1) / med))
    return tuple(np.mean(out, axis=0))


def jitter(px, valid):
    #2nd difference only across truly consecutive frames (a skipped frame would fake a huge acceleration)
    valid = np.asarray(valid)
    ok = (valid[2:] - valid[:-2]) == 2
    shin = np.median(np.linalg.norm(px[:, KNEE[0]] - px[:, ANKLE[0]], axis=1))
    res = {}
    for name, (l, r) in [("ankle", ANKLE), ("toe", TOE), ("heel", HEEL)]:
        acc = []
        for j in (l, r):
            a = px[2:, j] - 2 * px[1:-1, j] + px[:-2, j]
            acc.append(np.linalg.norm(a, axis=1)[ok] / shin)
        acc = np.concatenate(acc)
        res[name] = (float(np.median(acc)), float(np.percentile(acc, 95)))
    return res


def frame_count(video):
    cap = cv2.VideoCapture(os.path.join(ROOT, "Videos", video))
    #counting by reading, CAP_PROP_FRAME_COUNT can be off for .MOV
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def draw_leg_points(img, px):
    for (l, r) in (KNEE, ANKLE, TOE, HEEL):
        for j, col in ((l, LEFT_COL), (r, RIGHT_COL)):
            cv2.circle(img, (int(px[j, 0]), int(px[j, 1])), 9, col, -1)
    #thin lines knee->ankle->heel->toe per leg so a swapped leg is obvious at a glance
    for side, col in ((0, LEFT_COL), (1, RIGHT_COL)):
        chain = [KNEE[side], ANKLE[side], HEEL[side], TOE[side]]
        for a, b in zip(chain, chain[1:]):
            cv2.line(img, (int(px[a, 0]), int(px[a, 1])), (int(px[b, 0]), int(px[b, 1])), col, 3)
    return img


def save_overlays(video, data, gt, n=8):
    #side by side YOLO | RTMPose at the first n hand labelled strikes. blue = what the model calls left
    cap = cv2.VideoCapture(os.path.join(ROOT, "Videos", video))
    out_dir = os.path.join(OUT_DIR, "overlays")
    os.makedirs(out_dir, exist_ok=True)
    for f, leg in gt[:n]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            continue
        panels = []
        for b in BACKENDS:
            valid = data[b]["Valid Frames"]
            img = frame.copy()
            if f in valid:
                draw_leg_points(img, data[b]["Non-Normalised Keypoints"][valid.index(f)])
            cv2.putText(img, f"{b}  frame {f}  TRUE strike: {leg}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            panels.append(img)
        cv2.imwrite(os.path.join(out_dir, f"{os.path.splitext(video)[0]}_f{f:04d}_{leg}.png"), np.hstack(panels))
    cap.release()


def main(videos):
    gt = load_gt()
    summary = {}
    for video in videos:
        total = frame_count(video)
        data = {b: raw_pose(video, b) for b in BACKENDS}
        summary[video] = {}
        for b in BACKENDS:
            r = data[b]
            valid = r["Valid Frames"]
            norm = np.asarray(r["Normalised Keypoints"], dtype=float).reshape(len(valid), 21, 2)
            px = np.asarray(r["Non-Normalised Keypoints"], dtype=float)
            rate, segs = swap_stats(norm)
            s = {"detection_rate": len(valid) / total, "swap_rate": rate, "swap_segments": segs,
                 "foot_len_cv": foot_length_cv(px), "jitter": jitter(px, valid)}
            if video == "Video18.mp4":
                s["gt_leg_agreement"] = gt_leg_agreement(px, valid, gt)
            if "Scores" in r:
                sc = np.asarray(r["Scores"])
                s["mean_conf_toe_heel"] = float(sc[:, 17:21].mean())
            summary[video][b] = s
        if video == "Video18.mp4":
            save_overlays(video, data, gt)

    #the report
    for video, per in summary.items():
        print(f"\n=== {video}")
        print(f"{'':28s}{'YOLO (finetuned)':>20s}{'RTMPose-x':>20s}")
        rows = [
            ("detection rate", lambda s: f"{s['detection_rate']*100:.1f}%"),
            ("leg swap rate (frames)", lambda s: f"{s['swap_rate']*100:.1f}%"),
            ("leg swap stretches", lambda s: f"{s['swap_segments']}"),
            ("GT leg agreement @strike", lambda s: f"{s['gt_leg_agreement'][0]*100:.0f}% (n={s['gt_leg_agreement'][1]})" if "gt_leg_agreement" in s else "-"),
            ("foot length CV", lambda s: f"{s['foot_len_cv'][0]:.3f}"),
            ("foot length IQR/median", lambda s: f"{s['foot_len_cv'][1]:.3f}"),
            ("jitter ankle med/p95", lambda s: "{:.3f}/{:.3f}".format(*s['jitter']['ankle'])),
            ("jitter toe med/p95", lambda s: "{:.3f}/{:.3f}".format(*s['jitter']['toe'])),
            ("jitter heel med/p95", lambda s: "{:.3f}/{:.3f}".format(*s['jitter']['heel'])),
            ("mean toe/heel confidence", lambda s: f"{s['mean_conf_toe_heel']:.2f}" if "mean_conf_toe_heel" in s else "-"),
        ]
        for name, fmt in rows:
            print(f"{name:28s}{fmt(per['yolo']):>20s}{fmt(per['rtmpose']):>20s}")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\noverlays + summary.json in {OUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=DEFAULT_VIDEOS)
    main(ap.parse_args().videos)
