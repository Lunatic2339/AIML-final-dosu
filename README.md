# ROK Army Calisthenics (국군도수체조) — 12-move recognition from 3D pose

AI & ML (2026-2) final project.
A video of a person doing the ROK Army calisthenics is turned into MediaPipe 3D keypoints, and an MLP says **which of the 12 moves is being done at every frame**.

- **Input**: a 3-second window centred on each frame (33 joints × xyz = 99 values), resampled to 90 frames.
- **Model**: the provided MLP, unchanged (Flatten 90×99 → 128 → 64 → 24 labels; the 24 labels are merged back into 12 moves).
- **Output**: one move per frame, shown on the demo video.

| # | Move | 국군도수체조 | # | Move | 국군도수체조 |
|---|---|---|---|---|---|
| 01 | Leg | 다리운동 | 07 | Trunk | 몸통운동 |
| 02 | Arm | 팔운동 | 08 | Arm-leg 1 | 팔다리운동1 |
| 03 | Neck | 목운동 | 09 | Whole-body | 온몸운동 |
| 04 | Chest | 가슴운동 | 10 | Jump | 뜀뛰기운동 |
| 05 | Side | 옆구리운동 | 11 | Arm-leg 2 | 팔다리운동2 |
| 06 | Back-belly | 등배운동 | 12 | Breathing | 숨쉬기운동 |

---

## 1. Environment

- **Python 3.10** (MediaPipe 0.10.21 supports Python ≤ 3.12)
- Install:

```bash
conda create -n dosu python=3.10 -y
conda activate dosu
pip install -r requirements.txt
```

- Optional: `ffmpeg` on `PATH`. The demo then gets H.264 video (and the original sound when the raw video is present). Without it the demo is saved with OpenCV (mp4v, no sound).
- **Run every command from the repository root** (the folder with this README). All paths in the code are relative to it.

## 2. What is in this repository

| Path | Contents | In repo |
|---|---|---|
| `data/raw_keypoints/` | MediaPipe keypoints of the 9 sources used (7 training people + 2 test videos) | yes |
| `data/dosu_labels.csv` | Hand-made labels: start / end second of each move in each video | yes |
| `data/dosu_labels_quarters.csv` | Each move split into 4 quarters (made by `scripts/label_quarters_dosu.py`) | yes |
| `data/dosu_videos.csv` | Source of every video (YouTube URL, title) | yes |
| `data/dosu_video_info.csv`, `data/dosu_crops.csv` | fps / frame count, crop range for videos with several people | yes |
| `checkpoints/final/` | The 3 final models (`E_win_seed<seed>.pth`) | yes |
| `results/` | All result tables and charts | yes, except videos and images that show video frames (faces) |
| `data/processed/`, `data/dataset/` | Post-processed keypoints and datasets | **no** — made by steps 1–3 below |
| `checkpoints/val_cv/`, `checkpoints/val_fixed/` | Validation models | **no** — made by `p3 ... cv` / `fixed` |
| `data/raw_videos/` | Raw videos | **no** (videos are not uploaded) |

Code:

- `scripts/*_dosu.py` — our code. Each file is a copy of the provided script; changed lines are marked `[수정]` (modified) or `[추가]` (added).
- `scripts/p1_*.py … p4_*.py` without `_dosu` — the provided baseline code, kept unchanged for comparison.
- `scripts/check/` — validation and analysis scripts used for the report. `failure_clips_dosu.py` and `side_check_dosu.py` cut frames out of the raw videos, so they need `data/raw_videos/`.

## 3. Data

- **Training / validation**: 7 people from 6 public YouTube videos (sources in `data/dosu_videos.csv`). Video `qrDoX1XCsPs` has two people (cropped left / right); `z43K8r7Vyg8` uses the middle person.
- **Test** (never used for training or for choosing any setting; scored once at the end):
  - `1D3AEkrSjzQ` — YouTube, a different person and place
  - `self1216` — recorded by me on 2026-12-16
- **Labels**: the start / end of each move was labelled by hand. Each move is then split into 4 quarters automatically (the body returns to the start pose at the end of every quarter). Validation is split **by video** (leave one video out, 6 folds).
- **24 training labels** = 12 moves × 2. Every move is done as 2 sets, and the 2 labels are the first and second half of a set (quarters 1, 3 vs 2, 4). For moves 05, 07 and 09 (left / right mirrored), the 2 labels are instead the side the head leans to. Predictions are merged back to 12 moves.

## 4. How to run

Times are from a CPU-only Windows PC (no GPU needed).

### Quick path — use the included models (~4 min)

```bash
python scripts/p1_2_post_processing_dosu.py      # 1. post-processing      → data/processed/   (35 s)
python scripts/p4_predict_dosu.py test           # 5. test (2 videos)      → results/test/     (10 s)
python scripts/p4_predict_dosu.py demo           # 6. demo video           → results/demo/     (3 min)
```

### Full path — rebuild the datasets and retrain (~11 min)

```bash
python scripts/p1_2_post_processing_dosu.py      # 1. post-processing (assignment 3 method)  → data/processed/          (35 s)
python scripts/p2_create_dataset_dosu.py         # 2. quarter / half / move datasets         → data/dataset/            (3 s)
python scripts/p2_create_window_dataset_dosu.py  # 3. 3-s window dataset (used by E_win)     → data/dataset/window_*    (10 s)
python scripts/p3_train_mlp_dosu.py final E_win  # 4. final models, 3 seeds, 30 epochs       → checkpoints/final/       (6.5 min)
python scripts/p4_predict_dosu.py test           # 5. test                                    → results/test/            (15 s)
python scripts/p4_predict_dosu.py demo           # 6. demo video                              → results/demo/            (3 min)
```

Step 4 overwrites the included models in `checkpoints/final/`. Training uses fixed seeds, so the retrained models come out the same.

**Checked on 2026-12-17** with only the files of this repository in a new folder, a new Python 3.10 environment and `pip install -r requirements.txt`: every step above ran, the retrained models were bit-identical to the included ones, and `results/test/` came out byte-identical.

### Validation (optional, tens of minutes)

```bash
python scripts/p3_train_mlp_dosu.py cv E_win     # 6 folds × 3 seeds = 18 models → checkpoints/val_cv/
python scripts/check/sliding_val_dosu.py E_win   # frame-level validation score  → results/sliding_val/
python scripts/check/baseline_mlp_dosu.py        # provided code as is, same validation → results/baseline/
```

The baseline keeps the provided pipeline (raw keypoints, 30-frame windows every 15 frames, MLP 2,970 → 128 → 64 → 12, best validation epoch) and changes only what our videos require: the label of a window is the move at its centre frame, and every frame is predicted from the 30-frame window centred on it.

`p3_train_mlp_dosu.py <fixed|cv|final> [A|B|C|D|E|E_win|all] [seed|all] [epochs]` — `A`–`E` are the label experiments in the report.

### Step 0 (not needed)

`scripts/p1_create_raw_keypoints_dosu.py` downloads the videos and extracts the keypoints. The raw videos are not in the repository, so the reproduction starts from the included keypoints (step 1).

## 5. Demo

```bash
python scripts/p4_predict_dosu.py demo
```

- Video: `self1216` (unseen test video), every frame. Model: seed 71903002, chosen before the test.
- Screen: a 3-s title card with the 12 moves; a top box with the predicted move, its confidence, the true move and CORRECT / WRONG; a bottom timeline (true moves, and where the prediction was right or wrong).
- **Without the raw video** (as in this repository) the person is drawn as a skeleton from the keypoints → `results/demo/dosu_self1216_demo_skeleton.mp4`. The predictions are the same.
- With `data/raw_videos/dosu_self1216.mp4` present, the boxes are drawn on the video → `results/demo/dosu_self1216_demo.mp4` (the demo video submitted to E-class).

| Correct (0:33, move 03) | Wrong (1:17, move 07 predicted as 10) |
|---|---|
| <img src="results/demo/snap_correct_skeleton.jpg" width="300"> | <img src="results/demo/snap_wrong_skeleton.jpg" width="300"> |

## 6. Results

Frame accuracy over the 12 moves, mean ± SD over 3 seeds.

| | Frame accuracy |
|---|---|
| Baseline: the provided code unchanged, same validation | 79.1 ± 0.2 % |
| Validation (6-fold, leave one video out) | **84.1 ± 0.9 %** (+5.0 over the baseline) |
| Test `1D3AEkrSjzQ` (YouTube) | **87.5 ± 0.4 %** |
| Test `self1216` (self-recorded) | **78.7 ± 3.8 %** |
| Test, mean of the 2 videos | 83.1 ± 2.1 % |

- Training on 3-s windows taken every 0.25 s (`E_win`) instead of on quarter clips (`E`) raised the validation score from 48.5 ± 1.1 % to 84.1 ± 0.9 %, because the windows the model sees at prediction time do not line up with move boundaries.
- Weakest cases: move 02 in `1D3AEkrSjzQ` (19 %), moves 06 and 04 in `self1216` (56 %, 63 %). See `results/failure/`.

| File | What |
|---|---|
| `results/test/E_win_summary.txt` | Test score per video and per move |
| `results/sliding_val/E_win_summary.txt` | Validation score per person |
| `results/baseline/summary.txt` | Provided code vs final model, per person |
| `results/val_cv/` | Label experiments A–E (per fold, per seed) |
| `results/failure/` | Confusion matrices and failure analysis |
