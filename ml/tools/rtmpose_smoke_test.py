#Step 1 of the RTMPose swap: proving the models actually work on ONE frame before i build anything on top of them.
#Checks 3 things: (1) the halpe26 keypoint order is what the 21-slot remap assumes, (2) CoreML gives the same
#keypoints as plain CPU (so the M2 speedup isnt quietly changing the numbers), (3) how long a frame takes, so i
#know how long regenerating all ~17k frames is gonna take locally
import os
import sys
import time
import cv2
import numpy as np
from rtmlib import YOLOX, RTMPose
from rtmlib.visualization.skeleton.halpe26 import halpe26

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
#testing the EXACT loader + remap the pipeline uses, not a copy of it
from utils.pose_backend import (ROOT, DET_ONNX, POSE_ONNX, DET_INPUT_SIZE, POSE_INPUT_SIZE, DET_SCORE_THR,
                                HALPE26_TO_21, load_rtmpose_models)

VIDEO = os.path.join(ROOT, "Videos/Video18.mp4")
#frame 26 is a hand labelled LEFT strike in video18_gait_labels.json, so the heel/toe should be easy to judge here
TEST_FRAME = 26
OUT_PNG = sys.argv[1] if len(sys.argv) > 1 else "rtmpose_smoke_test.png"

EXPECTED_21_NAMES = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
                     'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
                     'right_knee', 'left_ankle', 'right_ankle', 'left_big_toe', 'right_big_toe', 'left_heel', 'right_heel']


def check_keypoint_order():
    #if this mapping is off every foot metric is silently wrong, so its asserted not assumed
    names = {v["id"]: v["name"] for v in halpe26["keypoint_info"].values()}
    mapped = [names[i] for i in HALPE26_TO_21]
    assert mapped == EXPECTED_21_NAMES, f"remap is wrong: {mapped}"
    print("keypoint order OK:", mapped[15:])


def load_cpu_models():
    #plain CPU reference to check CoreML against
    det = YOLOX(DET_ONNX, model_input_size=DET_INPUT_SIZE, det_mode="human", score_thr=DET_SCORE_THR, backend="onnxruntime", device="cpu")
    pose = RTMPose(POSE_ONNX, model_input_size=POSE_INPUT_SIZE, backend="onnxruntime", device="cpu")
    return det, pose


def run(det, pose, frame):
    boxes = det(frame)
    #one runner only, boxes come out of NMS sorted by score so [0] is the best one
    box = boxes[0]
    kpts, scores = pose(frame, bboxes=[box])
    return box, kpts[0][HALPE26_TO_21], scores[0][HALPE26_TO_21]


def time_it(det, pose, frame, n=10):
    run(det, pose, frame)  #warmup, CoreML compiles on the first call
    t0 = time.perf_counter()
    for _ in range(n):
        det(frame)
    t_det = (time.perf_counter() - t0) / n
    box = det(frame)[0]
    t0 = time.perf_counter()
    for _ in range(n):
        pose(frame, bboxes=[box])
    t_pose = (time.perf_counter() - t0) / n
    return t_det, t_pose


def draw(frame, box, kpts, scores):
    img = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for i, (x, y) in enumerate(kpts):
        #feet in big colours (L = blue, R = orange), everything else small white
        if i in (17, 19):
            col, r = (255, 0, 0), 7
        elif i in (18, 20):
            col, r = (0, 140, 255), 7
        else:
            col, r = (255, 255, 255), 4
        cv2.circle(img, (int(x), int(y)), r, col, -1)
        if i >= 15:
            cv2.putText(img, f"{EXPECTED_21_NAMES[i]} {scores[i]:.2f}", (int(x) + 8, int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return img


if __name__ == "__main__":
    check_keypoint_order()

    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, TEST_FRAME)
    ok, frame = cap.read()
    cap.release()
    assert ok, "couldnt read the test frame"
    print("frame shape:", frame.shape)

    det_cpu, pose_cpu = load_cpu_models()
    det_ml, pose_ml = load_rtmpose_models()
    print("coreml providers:", pose_ml.session.get_providers())

    box_cpu, k_cpu, s_cpu = run(det_cpu, pose_cpu, frame)
    box_ml, k_ml, s_ml = run(det_ml, pose_ml, frame)
    #CoreML MLProgram runs in fp32 so this should be ~0. Anything over a pixel = CoreML is changing the keypoints
    print(f"coreml vs cpu: max keypoint diff {np.abs(k_cpu - k_ml).max():.2f}px, max bbox diff {np.abs(box_cpu - box_ml).max():.2f}px")

    for name, (d, p) in [("cpu", time_it(det_cpu, pose_cpu, frame)), ("coreml", time_it(det_ml, pose_ml, frame))]:
        per_frame = d + p
        print(f"{name:7s} det {d*1000:6.1f} ms | pose {p*1000:6.1f} ms | {1/per_frame:5.1f} fps | ~17k frames = {17000*per_frame/60:5.1f} min")

    print("heel/toe scores (L toe, R toe, L heel, R heel):", np.round(s_ml[17:], 2))
    cv2.imwrite(OUT_PNG, draw(frame, box_ml, k_ml, s_ml))
    print("overlay ->", OUT_PNG)
