# scripts/download_and_extract.py
# [추가] 기말: 국군도수체조 영상 → 3D 키포인트 (교수님 p1_create_raw_keypoints.py 복사본)
#        유튜브에서 받는 대신, data/raw_videos/ 에 넣어 둔 영상(data/dosu_videos.csv 목록)을 읽어서 추출
#        실행: final_project 폴더에서 (conda activate aiml3)
#              python scripts/p1_create_raw_keypoints_dosu.py
#        이미 뽑은 영상(data/raw_keypoints/<이름>.npz 가 있으면)은 건너뜀 → 중간에 꺼도 다시 돌리면 이어서

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
VIDEO_LIST_CSV = os.path.join(ROOT, "data", "dosu_videos.csv")        # [추가] 쓸 영상 목록
VIDEO_INFO_CSV = os.path.join(ROOT, "data", "dosu_video_info.csv")    # [추가] 영상별 fps·프레임 수 기록 (나중에 초 ↔ 프레임 변환)
CROP_CSV = os.path.join(ROOT, "data", "dosu_crops.csv")               # [추가] 잘라서 한 사람만 남길 영상 목록

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                # disable=True
                disable=False        # [수정] 영상이 길어서 진행 막대를 보이게
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

# [추가] 여러 명이 나오거나 화면에 보조 그림이 있는 영상: 프레임 좌우를 잘라 한 사람만 남긴 뒤 추출 (data/dosu_crops.csv)
#        x0, x1 = 남길 가로 범위(0~1 비율), t0, t1 = 추출할 시간 범위(초, 라벨 구간 + 여유)
#        frame 번호는 원본 영상의 프레임 번호 그대로 저장 → 라벨(초) × fps 로 바로 맞출 수 있음
#        화면 좌표(pose_landmarks)도 <name>_img.npz 로 따로 저장 (원본 화면 기준 0~1) → 다른 사람을 잡았는지, 팔다리가 잘렸는지 확인용
def extract_3d_keypoints_crop(video_path, name, x0, x1, t0, t1, dir_path=RAW_KEYPOINT_DIR):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    f0, f1 = int(round(t0 * fps)), int(round(t1 * fps))
    pose_rows = []
    img_rows = []                                    # [frame, landmark, x, y, visibility] (원본 화면 기준)
    pbar = tqdm(total=f1 - f0, desc=f"Extracting (crop {x0:.2f}-{x1:.2f})", ascii=True, dynamic_ncols=False)
    frame_idx = 0
    while frame_idx < f1:
        ret, frame = cap.read()                      # 앞부분도 순서대로 읽기만 함 (cap.set 으로 건너뛰면 프레임 번호가 어긋날 수 있어서)
        if not ret:
            break
        if frame_idx >= f0:
            W = frame.shape[1]
            crop = frame[:, int(x0 * W):int(x1 * W)]
            res = pose_model.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({"frame": frame_idx, "landmark": i, "x": lm.x, "y": -lm.y, "z": lm.z,
                                      "visibility": lm.visibility})
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    img_rows.append([frame_idx, i, x0 + lm.x * (x1 - x0), lm.y, lm.visibility])   # 잘린 화면 → 원본 화면 좌표
            pbar.update(1)
        frame_idx += 1
    cap.release()
    pbar.close()
    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=pd.DataFrame(pose_rows).to_numpy())
    np.savez(f"{dir_path}/{name}_img.npz", data=np.array(img_rows))
    print(f"📌 Saved 3D keypoints → {out_path}")


# [추가] 영상이 바뀔 때마다 BlazePose를 새로 만듦 (앞 영상의 추적 상태가 다음 영상 첫 프레임에 남지 않게)
def reset_pose_model():
    global pose_model
    pose_model.close()
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def main_original():           # [수정] 교수님 원래 main (유튜브 주소로 받기) — 이름만 바꿔서 남겨 둠
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    url_list=["https://youtube.com/shorts/4cXq-NPj4Gc?si=RQGn3DKUdBlmh-2Y"]
    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data

# [추가] 기말 main: data/raw_videos/ 의 국군도수체조 영상 → data/raw_keypoints/<이름>.npz
def main():
    videos = pd.read_csv(VIDEO_LIST_CSV)
    info = []
    for i, row in videos.iterrows():
        video_path = os.path.join(RAW_VIDEO_DIR, row["name"] + ".mp4")
        cap = cv2.VideoCapture(video_path)
        info.append([row["name"], cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))])
        cap.release()
        if os.path.exists(os.path.join(RAW_KEYPOINT_DIR, row["name"] + ".npz")):
            print(f"[{i + 1}/{len(videos)}] 이미 있음 → 건너뜀: {row['name']}")
            continue
        print(f"[{i + 1}/{len(videos)}] {row['name']}  ({row['title']})")
        reset_pose_model()
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, row["name"])
    pd.DataFrame(info, columns=["name", "fps", "total_frames"]).to_csv(VIDEO_INFO_CSV, index=False, encoding="utf-8-sig")
    print(f"📌 Saved video info → {VIDEO_INFO_CSV}")

    # [추가] 잘라서 다시 뽑을 영상 (data/dosu_crops.csv) → data/raw_keypoints/<name>.npz
    crops = pd.read_csv(CROP_CSV)
    for i, row in crops.iterrows():
        if os.path.exists(os.path.join(RAW_KEYPOINT_DIR, row["name"] + ".npz")):
            print(f"[crop {i + 1}/{len(crops)}] 이미 있음 → 건너뜀: {row['name']}")
            continue
        print(f"[crop {i + 1}/{len(crops)}] {row['name']}  ({row['note']})")
        reset_pose_model()
        extract_3d_keypoints_crop(os.path.join(RAW_VIDEO_DIR, row["video"] + ".mp4"), row["name"],
                                  row["x0"], row["x1"], row["t0"], row["t1"])


if __name__ == "__main__":
    main()
