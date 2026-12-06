#The ONE place a pose model gets run. RTMPose-x halpe26 hands back the exact same dict in the exact same 21 keypoint
#layout the old finetuned YOLO did, so everything downstream (side correction, compute_all_metrics, the LSTM,
#inference_metrics) has no idea which model made the keypoints. YOLO is retired to archive/yolo/ (yolo_pose.py)
#
#21 slot layout (straight out of the old YOLO final_model.pt's kpt_names):
# 0-16 = COCO body (5/6 shoulders, 11/12 hips, 13/14 knees, 15/16 ankles), 17/18 = L/R big toe, 19/20 = L/R heel
import os
import pickle
import cv2
import numpy as np
import torch

#repo root worked out from where this file sits, so the code runs from any checkout (server, docker), not just my laptop
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

#Which pose model inference uses. RTMPose + the LSTM retrained on raw RTMPose features beat YOLO on the held out
#videos (strike F1 0.952 vs 0.863, toe off 0.892 vs 0.620), so its the only one now. The name still tags the caches
#and the LSTM weight files, so if a pose model ever gets swapped again the old files cant get mixed in
POSE_BACKEND = "rtmpose"
BACKENDS = ("rtmpose",)

#Biggest halpe26 setup rtmlib has (its "performance" pairing). Pinned by file instead of rtmlib's mode= presets so the
#models cant silently change between runs. Downloaded from the openmmlab onnx_sdk links into ml/weights/rtmpose/
RTM_DIR = os.path.join(ROOT, "ml/weights/rtmpose")
DET_ONNX = os.path.join(RTM_DIR, "yolox_x_8xb8-300e_humanart-a39d44ed.onnx")
POSE_ONNX = os.path.join(RTM_DIR, "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.onnx")
DET_INPUT_SIZE = (640, 640)
POSE_INPUT_SIZE = (288, 384)   #(w, h)
#YOLO's predict() default conf is 0.25, rtmlib's default of 0.7 would drop way more frames than YOLO ever did
DET_SCORE_THR = 0.3

#CoreML on the M2. MLProgram has to be set explicitly: rtmlib's default (NeuralNetwork format) CRASHES on the YOLOX
#detector (output shape rank mismatch) and moves the pose keypoints by up to 3.4px vs CPU. MLProgram runs in fp32, gave
#0.00px difference vs CPU on the smoke test frame and is ~6x faster on the detector (139ms vs 864ms)
COREML_PROVIDERS = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                    "CPUExecutionProvider"]
#CUDA for the EC2 gpu worker (L4 on a g6). cudnn's conv algo search is exhaustive by default which makes the first
#frames crawl, HEURISTIC is plenty for a fixed input size
CUDA_PROVIDERS = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]


def pick_providers():
    #whichever accelerator this onnxruntime build actually has: cuda on the gpu box, coreml on the M2, cpu otherwise.
    #STRIDELENS_ORT_PROVIDER=cpu forces cpu (handy for checking a gpu run against cpu)
    import onnxruntime as ort
    forced = os.getenv("STRIDELENS_ORT_PROVIDER", "").lower()
    available = ort.get_available_providers()
    if forced == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        #onnxruntime-gpu[cuda,cudnn] ships the cuda libs as pip wheels, they have to be preloaded before a session
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        return CUDA_PROVIDERS
    if "CoreMLExecutionProvider" in available:
        return COREML_PROVIDERS
    return ["CPUExecutionProvider"]

#halpe26 -> the 21 slots. 20/21 = L/R big toe, 24/25 = L/R heel. head/neck/hip (17-19) + small toes (22/23) dropped.
#Checked against rtmlib's halpe26 keypoint names in ml/tools/rtmpose_smoke_test.py
HALPE26_TO_21 = list(range(17)) + [20, 21, 24, 25]

_rtm_models = None


def load_rtmpose_models():
    #Loaded once and reused, CoreML compiling the models takes a few seconds and theres no point doing it per video.
    #rtmlib cant pass provider options through, so the models get built on CPU and then their session is swapped
    #for a CoreML MLProgram one (the pre/post processing rtmlib does stays exactly the same)
    global _rtm_models
    if _rtm_models is None:
        import onnxruntime as ort
        from rtmlib import YOLOX, RTMPose
        det = YOLOX(DET_ONNX, model_input_size=DET_INPUT_SIZE, det_mode="human", score_thr=DET_SCORE_THR,
                    backend="onnxruntime", device="cpu")
        pose = RTMPose(POSE_ONNX, model_input_size=POSE_INPUT_SIZE, backend="onnxruntime", device="cpu")
        providers = pick_providers()
        det.session = ort.InferenceSession(DET_ONNX, providers=providers)
        pose.session = ort.InferenceSession(POSE_ONNX, providers=providers)
        _rtm_models = (det, pose)
    return _rtm_models


def rtmpose_frame(frame):
    #One frame -> (bbox [x1,y1,x2,y2], pixel keypoints (21, 2), scores (21,)) or None if nobody was found.
    #Theres only one RUNNER, but gym videos have people walking around in the background (Video14). On motion blurred
    #frames the detector sometimes scores a bystander ABOVE the runner, so taking the top score ([0]) grabbed the wrong
    #person on 39/1070 Video14 frames. The runner is always by far the biggest person in frame, so the LARGEST box wins
    det, pose = load_rtmpose_models()
    boxes = np.asarray(det(frame), dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return None
    box = boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]
    kpts, scores = pose(frame, bboxes=[box])
    return box, kpts[0][HALPE26_TO_21].astype(float), scores[0][HALPE26_TO_21].astype(float)


def _package(all_kpts, non_normalised_kpts, valid_frames, bboxes, scores=None):
    #The exact dict normalised_keypoints.py always returned. Flattened (n, 42) list for the normalised ones
    out = {"Normalised Keypoints": torch.tensor(all_kpts).flatten(1).tolist(), "Valid Frames": valid_frames,
           "Non-Normalised Keypoints": torch.tensor(non_normalised_kpts), "Bounding Boxes": bboxes}
    if scores is not None:
        #per keypoint confidence. Nothing in the LSTM uses it, its for the pose comparison (and maybe masking later)
        out["Scores"] = scores
    return out


def extract_pose_rtmpose(video_dir, progress=False):
    cap = cv2.VideoCapture(video_dir)
    all_kpts, non_normalised_kpts, valid_frames, bboxes, scores = [], [], [], [], []
    #Frames numbered from 0 in read order, same as YOLO's enumerate(stream) (which reads through cv2 as well). The
    #hand labels in strikefoot_data.json are these frame numbers, so this HAS to match or every label shifts
    index = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        res = rtmpose_frame(frame)
        if res is None:
            #same as YOLO: no person -> frame just isnt in Valid Frames
            continue
        box, kpts, score = res
        x1, y1, x2, y2 = box
        #exact same bbox normalisation YOLO used
        norm = np.stack([(kpts[:, 0] - x1) / (x2 - x1), (kpts[:, 1] - y1) / (y2 - y1)], axis=1)

        all_kpts.append(norm.tolist())
        non_normalised_kpts.append(kpts.tolist())
        valid_frames.append(index)
        bboxes.append([float(x1), float(y1), float(x2), float(y2)])
        scores.append(score.tolist())
        if progress and index % 100 == 0:
            print(f"  {os.path.basename(video_dir)}: frame {index}", flush=True)
    cap.release()
    return _package(all_kpts, non_normalised_kpts, valid_frames, bboxes, scores)


def extract_pose(video_dir, backend=POSE_BACKEND, progress=False):
    if backend == "rtmpose":
        return extract_pose_rtmpose(video_dir, progress)
    raise ValueError(f"unknown pose backend {backend!r}, expected one of {BACKENDS}")


#RAW (uncorrected, no anchor click) keypoints per video per backend, cached. The pose comparison, the event evaluation
#and the full training data regeneration all go through this, so a video only ever gets run through a model once.
#Separate from inference's normalised_keypoints_{backend}_{video}.pkl caches, those are already side corrected
RAW_CACHE_DIR = os.path.join(ROOT, "ml/weights/raw_pose_cache")


def extract_pose_cached(video, backend, progress=False):
    #video = file name inside Videos/ (with extension, e.g. "Video9.MOV")
    os.makedirs(RAW_CACHE_DIR, exist_ok=True)
    path = os.path.join(RAW_CACHE_DIR, f"raw_{backend}_{os.path.splitext(video)[0]}.pkl")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    res = extract_pose(os.path.join(ROOT, "Videos", video), backend, progress)
    res["Non-Normalised Keypoints"] = np.asarray(res["Non-Normalised Keypoints"])
    #write to a temp file first so a crash mid write cant leave a half pickle that looks finished
    with open(path + ".tmp", "wb") as f:
        pickle.dump(res, f)
    os.replace(path + ".tmp", path)
    return res
