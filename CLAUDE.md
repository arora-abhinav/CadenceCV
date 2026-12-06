# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

**StrideLens** (repo: CadenceCV) is a running-form analysis tool. It takes a single side-view running video (usually treadmill), detects gait events (foot strike / toe-off per leg), computes biomechanical metrics, compares them against published reference values, and generates a literature-grounded report via a RAG system. It measures and contextualises; it does not diagnose.

Three parts:
1. **Vision/ML pipeline** (`ml/src/`): video → RTMPose keypoints → gait events (bi-LSTM) → metrics JSON.
2. **RAG/report pipeline** (`ml/rag/`): metrics + runner intake → reference comparison → literature retrieval → LLM report.
3. **Backend** (`backend/`, see `backend/README.md`): FastAPI API → S3 presigned upload + Postgres `jobs` table → SQS FIFO → EC2 GPU worker (`analyse_video`) → RAG service (`run_pipeline`, Railway) → report via `GET /jobs/{id}`. Terraform in `backend/infra/terraform/`.

## Environment

The virtual environment is `.cadence_cv/` (not `venv/`):
```bash
source .cadence_cv/bin/activate
```

Pinned deps: `ml/requirements.txt`. Key packages: `rtmlib` + `onnxruntime` (RTMPose, CoreML execution provider), `torch`, `opencv-python`, `scipy`, `numpy`, `pandas`, `scikit-learn`, `mlflow`, `anthropic`, `sentence-transformers`, `rank_bm25`, `sqlalchemy` (+ Postgres/pgvector), `beautifulsoup4`/`lxml`, `python-dotenv`.

`.env` (gitignored) must provide `DATABASE_URL` (Postgres with pgvector) and AWS credentials for Bedrock (`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` or `AWS_BEARER_TOKEN_BEDROCK`, plus `AWS_REGION`). The LLM calls go through `AnthropicBedrockMantle`, not the Claude API; models are `BEDROCK_QUERY_MODEL`/`BEDROCK_REPORT_MODEL` (default `anthropic.claude-haiku-4-5` / `anthropic.claude-sonnet-5`). Backend services also read `backend/.env` (template: `backend/.env.example`); the worker's env is `backend/.env.worker`, pushed to SSM.

Pose extraction runs locally on the M2 via CoreML (~170 ms/frame, all 34 videos ≈ 1 h). Raw keypoints are cached per video in `ml/weights/raw_pose_cache/`, so only new videos cost time. Validate code changes on 1–2 videos.

## Running things

```bash
# Full inference on Video18 -> evaluate_metrics.json. From code (the backend's entry point):
#   from inference_metrics import analyse_video
#   analyse_video(video_path, shin_length_m, height_m, mass_kg=None, speed_kmh=None, out_path=None) -> dict
python ml/src/inference/inference_metrics.py

# LSTM event detection only, on the default video (Video18)
python ml/src/inference/footnet_inference.py

# Training data: videos -> raw keypoints -> LSTM features (+ label/leg audit printout)
python ml/regenerate_keypoints.py          # -> ml/data/frame_by_frame_keypoint_data.json (+ bbox_and_scores)
python ml/build_lstm_features.py           # -> ml/data/normalised_*.json  (--side-correct for the _side_corrected variant)

# Retrain the LSTM (overwrites ml/weights/footnet_lstm_best_rtmpose.pth + scaler_means_and_dev_rtmpose.pkl)
python ml/src/models/footnet_model.py      # --side-corrected trains the (losing) side-corrected variant

# Event-detection F1 (±2 frames) on the held-out videos + Video18, logged to MLflow
python ml/evaluate_events.py               # --weights rtmpose_sidecorrected to score the other weights

# RTMPose sanity check: keypoint-name assertion, CPU vs CoreML diff, timing, overlay
python ml/tools/rtmpose_smoke_test.py

# RAG: reference comparison -> Haiku queries -> dense+BM25 retrieval -> report
python ml/rag/sample_rag_system.py
python ml/rag/test_reference_values.py   # or pytest

# Backend tests (moto-mocked AWS + sqlite, no credentials)
pytest backend/tests -q

# RAG corpus ingestion (JATS XML in ml/rag/papers/ -> json -> Postgres)
python ml/rag/research_paper_parser.py   # -> documents.json
python ml/rag/chunk_jats.py              # -> corpus_chunks.json
python ml/rag/chunk_into_db.py           # insert (ON CONFLICT DO NOTHING)
python ml/rag/update_db.py               # push corrections to existing rows
```

Paths are resolved relative to each file (`pose_backend.ROOT` = repo root), so any checkout works. The RTMPose ONNX files in `ml/weights/rtmpose/` are gitignored and must be copied to a new machine (or downloaded from the OpenMMLab rtmlib links named in `pose_backend.py`).

## Architecture

### Inference data flow

```
Videos/<name>.mp4
  → utils/pose_backend.py           RTMPose: YOLOX-x detector (largest box = the runner) → RTMPose-x halpe26
                                    384x288 on the crop → remapped to the 21-slot layout, bbox-normalised
  → utils/normalised_keypoints.py   caches to ml/weights/normalised_keypoints_rtmpose_<video>.pkl
  → inference/side_correction.py    whole-video Viterbi fixes residual L/R flicker (rare with RTMPose). Default is
                                    correct_side_auto (majority naming, no click); normalised_keypoints.ANCHOR_CLICK
                                    = True brings back the OpenCV anchor-click window (correct_side)
  → inference/footnet_inference.py  build_frame_by_frame_data (utils/obtain_metrics.compute_all_metrics)
                                    → obtain_metrics.configure_data (40-frame windows, stride 2, z-scored)
                                    → bi-LSTM contact probabilities, averaged per (side, frame), > 0.35
                                    → rising edge = strike, falling edge = toe-off, per leg
                                    → enforce_same_leg_spacing dedups flicker
  → inference/inference_metrics.py  analyse_video() → calculate_metrics(...) → metrics dict (+ optional json)
  → ml/rag/sample_rag_system.py     reads evaluate_metrics.json
```

### Key files

| File | Role |
|---|---|
| `ml/src/utils/pose_backend.py` | The only place a pose model runs. RTMPose model paths, CoreML providers, `HALPE26_TO_21`, `extract_pose`, `extract_pose_cached` (raw cache), `POSE_BACKEND` (tags caches + LSTM weight files) |
| `ml/src/utils/normalised_keypoints.py` | Pose → side correction → per-video cache (cache stores the video path + backend and is invalidated if either changes) |
| `ml/src/inference/side_correction.py` | `correct_side` (inference, needs anchor click), `correct_side_auto` (no click, majority naming), `FLIP_IDX` |
| `ml/src/utils/obtain_metrics.py` | `compute_all_metrics(coords)`: per-frame LSTM features per leg; `configure_data`: inference windowing |
| `ml/src/models/footnet_model.py` | `LSTM_custom`, `CustomDataLoader(features, masks, labels)`, `configure_data_sliding_window`; training under `__main__` |
| `ml/src/training/data_loader.py` | Train/test split by video (test: `Video9`, `instavid_13`, `instavid_15`, `Video3`) from `normalised_strikefoot_data.json` |
| `ml/regenerate_keypoints.py` / `ml/build_lstm_features.py` | Rebuild training keypoints / features. `build_lstm_features` also aligns each video's leg naming to the labels and prints how many labelled strikes have the labelled foot in front (label audit) |
| `ml/evaluate_events.py` | The yardstick: strike/toe-off F1 at ±2 frames (timing-only and leg-aware), auto side correction instead of the click, MLflow experiment `event-detection` |
| `ml/src/inference/footnet_inference.py` | LSTM inference → `{frame: "l"/"r"}` strike and toe-off dicts |
| `ml/src/inference/inference_metrics.py` | `analyse_video` (the one entry point per upload) + `calculate_metrics`. `DEBUG_PLOTS` toggles knee-flexion timing plots |
| `ml/tools/label_review.py` | Saves images of labelled strikes where the labelled foot isn't in front, for hand re-checking |
| `ml/src/utils/numpy_encoder.py` | `NumpyEncoder`; always use it for `json.dump` of pipeline output |
| `ml/rag/reference_values.py` | Malisoux 2023 regression equations + 2024 symmetry IQRs → per-runner percentile/flag; `notable_findings` picks what to search for |
| `ml/rag/sample_rag_system.py` | Intake + reference report → Haiku query passages → dense (sentence-transformer) + BM25 retrieval → Sonnet report |
| `ml/rag/schemas/*.pgsql` | `documents` (provenance, licence, `text_surfaceable`, speed range, `cohort_id`) and `chunks` (`VECTOR(384)`, FK on `pmcid`) |
| `archive/yolo/` | Retired fine-tuned YOLO26x-pose: `yolo_pose.py`, `compare_pose.py` (raw YOLO vs RTMPose report), YOLO-era data and `weights/` (final_model.pt, YOLO LSTM weights; gitignored) |
| `archive/svm/` | Retired SVM event detector (d/u-frame RBF SVMs, flip-union inference, MLflow logging, `cleaned up data/`). Kept for comparison only |
| `archive/` (rest) | Legacy notebooks/scripts. Not used by anything live |

### LSTM

5 input features per frame per leg: `ankle_x_vel`, `tibial_angle`, `shin_velocity`, `ankle_y_vel`, `ankle_x_dist`. Bidirectional, 1 layer, 32 hidden, dropout 0.2, per-timestep contact logit, `BCEWithLogitsLoss` with `pos_weight`, 100 epochs AdamW, seed 0. Trained on the **uncorrected** normalised data on purpose (the side-corrected retrain lost on held-out videos with both YOLO and RTMPose), but side correction **is** applied at inference. The LSTM replaced the SVMs because it generalised better to unseen videos.

Current held-out F1 (`evaluate_events.py`, ±2 frames, micro over the 4 test videos): strike 0.952, toe-off 0.892; Video18 0.985 / 1.000. The YOLO pipeline it replaced: 0.863 / 0.620. Video3 is slow-motion (~100 frames/step), so ±2 frames is too strict there and its toe-offs score 0 (predictions run ~10 frames early).

### Keypoints (21-slot layout)

RTMPose halpe26 remapped by `HALPE26_TO_21 = list(range(17)) + [20, 21, 24, 25]` into the layout the old YOLO model defined: COCO 0–16, 17/18 = L/R big toe, 19/20 = L/R heel. Live code uses: 5/6 shoulders, 11/12 hips, 13/14 knees, 15/16 ankles, 17–20 heel/toe (foot strike angle). `FLIP_IDX = [0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17,20,19]`.

Keypoints are bbox-normalised (scale-invariant, not reflection-invariant). Running direction is canonicalised from forward trunk lean (`shoulder_x − hip_x`); horizontal features are multiplied by `direction`.

### Data files (`ml/data/`)

| File | Contents |
|---|---|
| `frame_by_frame_keypoint_data.json` | Every frame's 21-keypoint normalised RTMPose pose. Video names **with extensions** (`Video10.mp4`). Bboxes + per-keypoint confidences are in `frame_by_frame_bbox_and_scores.json` |
| `strikefoot_data.json` | Manual per-strike labels: `frame` (strike), `u_frame` (toe-off, may be null), `side` `L`/`R`, strike type, overstriding. **Bare** video names |
| `normalised_frame_by_frame_data.json` | LSTM features per frame/side (`side` is `left`/`right`) |
| `normalised_strikefoot_data.json` | Strike labels joined with normalised features (`side` is `L`/`R`). `_side_corrected` variants of both exist |
| `video18_gait_labels.json` | Hand-labelled Video18 ground-truth events, used for validation |

Gotchas: video names have extensions in the keypoint file but not elsewhere, so always normalise with `os.path.splitext` / `.split(".")[0]` before joining. Side is `left`/`right` in frame-by-frame data and `L`/`R` in strike data.

### Metrics (`evaluate_metrics.json`)

Cadence is in **steps per second** (×60 for SPM), from fps / median strike gap. Also:
- **Timing:** contact/flight/swing/aerial/stride time, duty factor.
- **Vertical oscillation:** in px and in cm. The cm value is scaled by the shin length, so it's one estimate and not validated.
- **Needs the stated treadmill speed (`speed_kmh`, otherwise `None`):** stride length (speed × stride time), running speed (just the input echoed), vertical ratio (VO / step length) and leg stiffness. On a treadmill the body doesn't travel, so distance can't come from the video.
- **Overstride lists, both signed by travel direction:**
  - shin test: tibia angle off vertical at touchdown, + = ankle ahead of the knee, 5°/10° thresholds;
  - COM test: heel ahead of the mid-hip, 5/10 cm thresholds. These are rule-of-thumb thresholds: a typical heel striker lands ~15 cm ahead, so most strikes read "severe".
- **Angles:** knee flexion at contact and excursion; foot strike angle (+ = heel strike); hip extension at toe-off (thigh behind the trunk line, signed); trunk lean.
- **Morin spring-mass estimates:** peak vGRF, COM drop, stiffness.
- **Symmetry:** step-time "stride length symmetry" % (too coarse at 30 fps to compare with references); VO symmetry %; knee flexion and foot strike angle asymmetry as absolute degrees.
- **`Warnings`:** a list of sentences, e.g. slow-motion video (cadence < 120 spm) or fewer than 6 strikes.

v1 scope is 11 displayed metrics; principle: no stacked estimates in user-facing output.

### RAG conventions

- Magnitude judgements ("short contact time") are made in code by `reference_values.py`, never by the retrievers or the LLM. Only flagged, non-estimated metrics plus intake findings (pain, weekly-km jump ≥10%) become queries.
- `REFERENCE_SPEED_RANGE_KMH = (8, 13)`; outside it, comparisons are flagged as extrapolated. Speed comes from the runner's stated treadmill speed (video-derived speed is not real yet).
- CC BY-NC-ND papers have `text_surfaceable = FALSE`: chunk internally, cite as a pointer.
- Research citations pasted into this project have often had hallucinated or wrong metadata. Verify DOIs/authors against a primary source before adding them (`docs/research_groundings.md` holds the verified set).

## Gotchas

- Slow-motion uploads (e.g. Video3, ~100 frames per step at 30 fps) break every timing metric by the slow-mo factor; `analyse_video` flags them in `Warnings` but can't correct them.
- Side correction runs without a click by default. With `ANCHOR_CLICK = True`, the first run on a new video opens an OpenCV window (press `1`/`2` for which ankle is the left leg, `n`/→ for next, `q` to abort). The cache records which mode made it.
- `CustomDataLoader` takes `(features, masks, labels)` in that order. Swapping them once made the LSTM learn the padding mask.
- `pose_backend.pick_providers()` picks CUDA (EC2 worker) > CoreML (Mac) > CPU; `STRIDELENS_ORT_PROVIDER=cpu` forces CPU. The worker image installs `rtmlib --no-deps` because rtmlib pins CPU `onnxruntime`, which would clobber `onnxruntime-gpu`.
- `ml/weights/` and `Videos/` are gitignored. Pose models are the two ONNX files in `ml/weights/rtmpose/`.
- CoreML must use `ModelFormat: MLProgram` (set in `pose_backend.COREML_PROVIDERS`). The default NeuralNetwork format crashes on YOLOX and shifts keypoints. rtmlib can't take provider options, so the sessions are swapped in after construction.
- The runner is the **largest** detected box, not the top-scoring one: gym videos have bystanders (Video14).
- Strike labels were made against YOLO-era leg naming. Under RTMPose, 94% of labelled strikes have the labelled foot in front. `python ml/tools/label_review.py` saves an image of each of the 47 that don't (mostly instavid_7/17) to `ml/weights/label_review/`. Some are label errors, some are RTMPose putting both ankles on one foot, so they need a human call.
- `mlflow.db` holds experiment history (SVM, LSTM, and the YOLO vs RTMPose `event-detection` runs).

## Code style

Comments are casual, first-person and explain *why* (lowercase-ish, informal). Match that voice; prefer inline `#` comments over docstrings, and keep existing comments verbatim unless asked.
