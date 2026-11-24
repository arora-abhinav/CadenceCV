#The retired finetuned YOLO26x-pose extractor (was pose_backend.extract_pose_yolo). Replaced by RTMPose-x halpe26 on
#2026-11-23: leg swap rate 4-43% vs 0-3%, held out strike F1 0.863 vs 0.952, toe off 0.620 vs 0.892.
#Kept so compare_pose.py can still be rerun. Needs ultralytics + weights/final_model.pt (both still here)
import os
import sys
sys.path.insert(0, "/Users/abhinavarora/Desktop/CadenceCV/ml/src")
from utils.pose_backend import _package

YOLO_WEIGHTS = os.path.join(os.path.dirname(__file__), "weights/final_model.pt")


def extract_pose_yolo(video_dir, progress=False):
    from ultralytics import YOLO
    model = YOLO(YOLO_WEIGHTS)
    #device="mps" = the M2 GPU. Gave 0.00px difference vs CPU on Video18 frames and its ~3x faster (223 vs 648 ms/frame)
    preds = model.predict(video_dir, imgsz=1280, stream=True, verbose=progress, device="mps")
    all_kpts = []
    non_normalised_kpts = []
    valid_frames = []
    bboxes = []
    for index, res in enumerate(preds):
        if len(res) == 0:
            continue
        #The highest confidence prediction keypoints
        kpts = res.keypoints.xy[0]
        #Corresponding person's bounding boxes
        bbox = res.boxes.xyxy[0]
        x1 = bbox[0]
        y1 = bbox[1]
        x2 = bbox[2]
        y2 = bbox[3]
        x_diff = x2 - x1
        y_diff = y2 - y1
        kpts_copy = kpts.clone().tolist()
        #Renamed to kp_index so it doesnt clobber the outer `index` (the actual frame number)
        for (kp_index, k) in enumerate(kpts):
            x, y = k
            x = (x - x1)/x_diff
            y = (y - y1)/y_diff
            kpts_copy[kp_index] = [float(x), float(y)]

        all_kpts.append(kpts_copy)
        valid_frames.append(index)
        non_normalised_kpts.append(kpts.tolist())
        #box needed so correct_side can un-normalise the kpts back to pixels for the marking display
        bboxes.append([float(x1), float(y1), float(x2), float(y2)])

    return _package(all_kpts, non_normalised_kpts, valid_frames, bboxes)
