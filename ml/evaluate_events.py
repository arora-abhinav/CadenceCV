#Step 5 of the RTMPose swap: one fixed yardstick for "how good is the whole event detector" so YOLO vs RTMPose (and
#old vs retrained LSTM weights) are compared on the exact same videos + the exact same scoring.
#
#Pipeline per video = what inference does, minus the anchor click:
#  raw pose keypoints -> correct_side_auto (viterbi, no click) -> build_frame_by_frame_data -> LSTM -> strikes/toe offs
#
#Scoring: an event counts as found if theres a predicted event within +-2 frames (one to one matching, per leg).
#Two flavours:
# - "any leg" F1: ignores which leg, purely is the TIMING right
# - "leg" F1: the leg has to be right too. Leg NAMES are arbitrary per video (the labels in strikefoot_data.json were
#   made against YOLO's naming), so both namings are scored and the better one is kept - this only ever flips a WHOLE video
#
#Truth:
# - held out test videos (Video9, instavid_13, instavid_15, Video3) -> strikefoot_data.json (frame / u_frame / side).
#   Those labels dont cover every stride, so only predictions inside the labelled stretch of each video are scored
# - Video18 -> the hand labelled ml/data/video18_gait_labels.json (covers the whole clip)
#
#Usage: python ml/evaluate_events.py --keypoints rtmpose --weights rtmpose
#(the YOLO runs it was compared against are in mlflow, the YOLO side of this is in archive/yolo/)
import os
import sys
import json
import argparse
import numpy as np

#repo root worked out from where this file sits, so the code runs from any checkout (server, docker), not just my laptop
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml/src"))
sys.path.insert(0, os.path.join(ROOT, "ml/src/inference"))
from side_correction import correct_side_auto
from footnet_inference import build_frame_by_frame_data, run_inference
from utils.pose_backend import extract_pose_cached

TOLERANCE = 2
TEST_VIDEOS = ["Video9.MOV", "instavid_13.mp4", "instavid_15.mp4", "Video3.mp4"]
GT_VIDEO = "Video18.mp4"
STRIKE_PATH = os.path.join(ROOT, "ml/data/strikefoot_data.json")
GT_PATH = os.path.join(ROOT, "ml/data/video18_gait_labels.json")


def truth_for(video):
    #-> (strikes [(side, frame)], toe_offs [(side, frame)], scored frame range or None for the whole video)
    if video == GT_VIDEO:
        raw = json.load(open(GT_PATH))
        d = [(leg, int(f)) for leg in ("L", "R") for f, ev in raw[leg].items() if ev == "d"]
        u = [(leg, int(f)) for leg in ("L", "R") for f, ev in raw[leg].items() if ev == "u"]
        return d, u, None
    name = os.path.splitext(video)[0]
    rows = [r for r in json.load(open(STRIKE_PATH)) if r["video"] == name]
    d = [(r["side"], int(r["frame"])) for r in rows]
    u = [(r["side"], int(r["u_frame"])) for r in rows if r.get("u_frame") is not None]
    frames = [f for _, f in d + u]
    return d, u, (min(frames) - TOLERANCE, max(frames) + TOLERANCE)


def predict(video, keypoints_backend, weights_backend):
    r = extract_pose_cached(video, keypoints_backend)
    valid = r["Valid Frames"]
    norm = np.asarray(r["Normalised Keypoints"], dtype=float).reshape(len(valid), 21, 2)
    #auto side correction stands in for the anchor click (which needs a human)
    corrected, _ = correct_side_auto(norm)
    fbf = build_frame_by_frame_data(corrected.reshape(len(valid), -1).tolist(), valid)
    strikes, toe_offs, _, _ = run_inference(fbf, weights_backend)
    return strikes, toe_offs


def match(pred, true, use_leg):
    #greedy one to one matching, closest pairs first. returns tp, fp, fn
    pairs = []
    for i, (ps, pf) in enumerate(pred):
        for j, (ts, tf) in enumerate(true):
            if abs(pf - tf) <= TOLERANCE and (not use_leg or ps == ts):
                pairs.append((abs(pf - tf), i, j))
    used_p, used_t = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used_p and j not in used_t:
            used_p.add(i); used_t.add(j)
    tp = len(used_p)
    return tp, len(pred) - tp, len(true) - tp


def swap_legs(events):
    return [("R" if s == "L" else "L", f) for s, f in events]


def score_video(video, keypoints_backend, weights_backend):
    d_true, u_true, span = truth_for(video)
    d_pred, u_pred = predict(video, keypoints_backend, weights_backend)
    if span is not None:
        d_pred = [e for e in d_pred if span[0] <= e[1] <= span[1]]
        u_pred = [e for e in u_pred if span[0] <= e[1] <= span[1]]

    res = {}
    for name, pred, true in (("strike", d_pred, d_true), ("toe_off", u_pred, u_true)):
        res[f"{name}_any"] = match(pred, true, use_leg=False)
    #pick the naming ONCE per video using both event types together, so strikes and toe offs cant each pick their own
    as_is = sum(match(p, t, True)[0] for p, t in ((d_pred, d_true), (u_pred, u_true)))
    flipped = sum(match(swap_legs(p), t, True)[0] for p, t in ((d_pred, d_true), (u_pred, u_true)))
    if flipped > as_is:
        d_pred, u_pred = swap_legs(d_pred), swap_legs(u_pred)
    res["strike_leg"] = match(d_pred, d_true, use_leg=True)
    res["toe_off_leg"] = match(u_pred, u_true, use_leg=True)
    res["n_pred"] = (len(d_pred), len(u_pred))
    res["n_true"] = (len(d_true), len(u_true))
    return res


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate(keypoints_backend, weights_backend, log_mlflow=True):
    per_video = {v: score_video(v, keypoints_backend, weights_backend) for v in TEST_VIDEOS + [GT_VIDEO]}
    keys = ["strike_any", "strike_leg", "toe_off_any", "toe_off_leg"]

    print(f"\n#### keypoints = {keypoints_backend} | LSTM weights trained on = {weights_backend} | +-{TOLERANCE} frames")
    print(f"{'video':18s}" + "".join(f"{k:>14s}" for k in keys) + f"{'pred/true d':>14s}")
    for v, r in per_video.items():
        print(f"{v:18s}" + "".join(f"{f1(*r[k]):14.3f}" for k in keys) + f"{'%d/%d' % (r['n_pred'][0], r['n_true'][0]):>14s}")

    #micro average over the held out test videos (Video18 reported on its own, its not part of the test split)
    summary = {}
    for k in keys:
        tp, fp, fn = np.sum([per_video[v][k] for v in TEST_VIDEOS], axis=0)
        summary[f"test {k} F1"] = f1(tp, fp, fn)
        summary[f"Video18 {k} F1"] = f1(*per_video[GT_VIDEO][k])
    print(f"{'TEST (micro)':18s}" + "".join(f"{summary[f'test {k} F1']:14.3f}" for k in keys))

    if log_mlflow:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT}/mlflow.db")
        mlflow.set_experiment("event-detection")
        with mlflow.start_run(run_name=f"kpts={keypoints_backend} weights={weights_backend}"):
            mlflow.log_params({"keypoints_backend": keypoints_backend, "weights_backend": weights_backend,
                               "tolerance_frames": TOLERANCE, "side_correction": "correct_side_auto"})
            mlflow.log_metrics({k.replace(" ", "_"): v for k, v in summary.items()})
    return summary, per_video


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", choices=["rtmpose"], default="rtmpose")
    #the tag footnet_model.py saved the weights under: rtmpose, rtmpose_sidecorrected
    ap.add_argument("--weights", default="rtmpose")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    evaluate(a.keypoints, a.weights, not a.no_mlflow)
