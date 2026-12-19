# [추가] 교수님 p1_2 복사본 (국군도수체조). 바꾼 곳은 [추가] / [수정] 표시, 원래 줄은 주석으로 남김
# 후처리: 과제3에서 실험으로 정한 최종 방법 F 를 그대로 씀 (함수·값·순서 모두 과제3 제출 코드
#         submission/scripts/p1_2_post_processing_a3.py 에서 그대로 복사, 과제3 결론 "기말에서는 모든 영상에 같은 F")
#         F = ④-0 몸 전체 뒤집힘 → ④ 팔다리 튐 → ① 가우시안 스무딩 σ 0.04초 → ② 가장 낮은 관절 = 바닥 (자르기 없음)
# 바꾼 것: ① 라벨(초)과 맞추려고 원본 프레임 번호를 같이 저장 ② 이번 데이터의 사람 8명만 처리
#         ③ Unity CSV 는 안 만듦 (영상당 수십 MB) ④ 재생은 이름을 줄 때만 ⑤ F 결과(_F.npy)와 visibility(_vis.npy) 저장
# 실행: final_project 폴더에서  python scripts/p1_2_post_processing_dosu.py   (재생: ... dosu_3bqXGMrfY4U)
import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


# [추가] 이번 데이터의 사람 8명 (여러 명이 나오는 영상은 넉넉하게 자른 키포인트)
PEOPLE = ["dosu_xDwU9iR9fzg", "dosu_3bqXGMrfY4U", "dosu_z43K8r7Vyg8_mid_wide", "dosu_qrDoX1XCsPs_L_wide",
          "dosu_qrDoX1XCsPs_R_wide", "dosu_O8iBqcw0Veo", "dosu_1D3AEkrSjzQ", "dosu_9FJvLKJk2Sw",
          "dosu_self1216"]          # [추가] 직접 찍은 영상 (데모·두 번째 테스트, 학습에는 안 씀)
# [추가] 키포인트 이름 → 영상 이름 (fps 는 data/dosu_video_info.csv 에서)
VIDEO_OF = {"dosu_z43K8r7Vyg8_mid_wide": "dosu_z43K8r7Vyg8", "dosu_qrDoX1XCsPs_L_wide": "dosu_qrDoX1XCsPs",
            "dosu_qrDoX1XCsPs_R_wide": "dosu_qrDoX1XCsPs"}
VIDEO_INFO_CSV = os.path.join(ROOT, "data", "dosu_video_info.csv")

# ---------------------------------------------------------------- [추가] 아래는 과제3 제출 코드 그대로 (F)
# [추가] 내 후처리 파라미터 (실험으로 정한 값)
TORSO_FLIP_ANGLE = 90     # ④-0 상체(골반 → 어깨)가 한 프레임에 이 각도(도) 넘게 돌아갔다가 JUMP_MAX_SEC 안에 돌아오면 "몸 전체 뒤집힘"
                          #      (정상 동작의 상체 회전은 최대 47°/프레임 → 30~120° 어디로 해도 치카 11초 구간만 잡힘)
JUMP_ANGLE = 75           # ④ 한 프레임 사이에 뼈 방향이 이 각도(도) 넘게 바뀌면 "튐"
JUMP_MAX_SEC = 0.3        # ④-0, ④ 튀었다가 이 시간 안에 원래 방향으로 돌아와야 오류로 봄 (초)
VIS_TH = 0.7              # ④ 그 구간에 visibility(신뢰도)가 이 값보다 낮은 프레임이 있어야 오류로 봄 (실제 빠른 동작은 안 건드리게)
FILL_SIGMA_SEC = 0.15     # ④ 튄 뼈 방향을 채울 때 쓰는 가우시안 σ (초)
SMOOTH_SIGMA_SEC = 0.04   # ① 가우시안 스무딩의 σ (초) — 교수님 Unity 로더의 ±2프레임 이동평균과 떨림이 같아지는 값.
                          #      그 떨림에서 가우시안이 이동평균 / 중앙값 / 속도 적응형보다 동작을 가장 많이 남김
                          # ② 바닥: 가장 낮은 관절 = 바닥, 자르기(clamp) 없음, 바닥 높이 스무딩 없음

# [추가] ④ 에 쓰는 뼈 (부모 → 자식). 몸통(어깨·골반)에서 바깥쪽 순서
BONE_CHAIN = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),   # 왼팔: 어깨 → 팔꿈치 → 손목 → 손
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),   # 오른팔
    (23, 25), (25, 27), (27, 29), (27, 31),             # 왼다리: 골반 → 무릎 → 발목 → 뒤꿈치, 발끝
    (24, 26), (26, 28), (28, 30), (28, 32),             # 오른다리
]


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []
    frames = []                                   # [추가] 원본 프레임 번호 (사람을 못 찾은 프레임은 빠져 있음)

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)
        frames.append(int(f))                     # [추가]

    # return np.array(pts_seq)   # (T,33,3)
    return np.array(pts_seq), np.array(frames)    # [수정] (T,33,3), (T,)


# [수정] 과제3 제출 코드의 옵션 버전 (기본값 clamp=True, ground="foot" 이면 교수님 원본과 똑같음)
# [수정] 옵션 추가 (기본값이면 원본과 똑같이 동작)
#   clamp=False      : 바닥 아래 자르기를 하지 않음
#   ground="lowest"  : ② 발끝 대신 33개 관절 중 가장 낮은 점을 바닥으로 씀
# def create_height_corrected_target(raw_seq):
def create_height_corrected_target(raw_seq, clamp=True, ground="foot"):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # [수정] ② 가장 낮은 관절을 바닥으로 (몸 전체를 옮기기만 하므로 자세는 안 바뀜)
    if ground == "lowest":
        foot_y = seq[:, :, 1].min(axis=1)

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    if clamp:                                      # [수정] clamp=False 이면 이 줄을 건너뜀
        seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

# ---------------------------------------------------------------- [추가] 과제3 제출 코드 그대로 (F 의 단계들)
# [추가] ① 스무딩 (가우시안 가중 이동평균)
def smooth_motion(seq, frames, sigma):
    """
    seq    : (T,33,3) — 시간 방향으로 평균낼 값
    frames : (T,) 각 행의 원래 프레임 번호
    sigma  : 가우시안 σ (프레임 단위). 앞뒤 3σ 프레임까지 보고, 가까운 프레임일수록 큰 비중
    사람을 놓친 프레임이 있으면 행이 붙어 있으므로, 행 순서가 아니라
    "원래 프레임 번호" 차이로 거리를 잼 (끊긴 자세가 섞이지 않게)
    """
    if sigma <= 0:
        return seq.copy()
    out = np.zeros_like(seq)
    for i in range(len(seq)):
        d = frames - frames[i]                     # 원래 프레임 번호 차이
        near = np.abs(d) <= 3 * sigma
        w = np.exp(-(d[near] ** 2) / (2 * sigma ** 2))
        w = w[:, None, None]                       # (n,) → (n,1,1)
        out[i] = (seq[near] * w).sum(axis=0) / w.sum()
    return out


# [추가] ④ 관절별 visibility (load_raw_keypoints 와 같은 순서)
def load_visibility(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])
    vis_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        vis_seq.append(group["visibility"].values.astype(float))   # (33,)
    return np.array(vis_seq)   # (T,33)


# [추가] ④ 두 방향 사이의 각도 (도)
def angle_between(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1)))


# [추가] ④-0 몸 전체가 갑자기 뒤집혔다가 돌아온 프레임 찾기
def find_flipped_frames(seq, frames, fps):
    """
    상체 방향(골반 가운데 → 어깨 가운데)이 한 프레임에 TORSO_FLIP_ANGLE 넘게 바뀌고,
    JUMP_MAX_SEC 안에 다시 크게 바뀌어 원래 방향으로 돌아오면 그 사이 프레임을 표시
    (치카 11.0~11.2초: 영상은 두 팔을 머리 위로 든 채 서 있는데 MediaPipe는 거꾸로 인식, 신뢰도는 0.99)
    팔다리 ④와 달리 신뢰도 조건은 없음 (MediaPipe가 확신하면서 틀리기 때문)
    반환: (T,) True / False
    """
    up = (seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    flipped = np.zeros(len(seq), dtype=bool)
    t = 1
    while t < len(seq) - 1:
        if angle_between(up[t], up[t - 1]) > TORSO_FLIP_ANGLE:                 # 갑자기 뒤집힘
            for e in range(t, len(seq) - 1):
                if frames[e] - frames[t] > JUMP_MAX_SEC * fps:
                    break
                back = angle_between(up[e + 1], up[e]) > TORSO_FLIP_ANGLE       # 다시 크게 바뀜
                same = angle_between(up[e + 1], up[t - 1]) < TORSO_FLIP_ANGLE   # 원래 방향으로 돌아옴
                if back and same:
                    flipped[t:e + 1] = True
                    t = e
                    break
        t += 1
    return flipped


# [추가] ④-0 뒤집힌 프레임은 자세 전체를 앞뒤 정상 프레임 사이에서 선형 보간
def fill_flipped_frames(seq, frames, flipped):
    out = seq.copy()
    good = np.where(~flipped)[0]
    for i in np.where(flipped)[0]:
        before = good[good < i][-1]
        after = good[good > i][0]
        w = (frames[i] - frames[before]) / (frames[after] - frames[before])   # 시간 비율
        out[i] = (1 - w) * seq[before] + w * seq[after]
    return out


# [추가] ④ 방향이 갑자기 튀었다가 돌아온 뼈 찾기
def find_flipped_bones(seq, vis, fps):
    """
    뼈마다 아래 세 가지를 모두 만족하는 구간(s ~ e)을 "튐"으로 표시
      1) s 에서 방향이 JUMP_ANGLE 넘게 바뀌고, e 다음 프레임에서 다시 JUMP_ANGLE 넘게 바뀜
      2) 튀기 직전(s-1)과 끝난 직후(e+1) 방향이 비슷함 (JUMP_ANGLE 이내) → 원래대로 돌아옴
         (실제로 빠르게 휘두른 팔은 중간 각도를 거쳐 가고, 바로 돌아오지 않음)
      3) 구간 길이는 JUMP_MAX_SEC 이하이고, 구간 안에 visibility < VIS_TH 인 프레임이 있음
    (예: 코트에 가려진 다리, 애니 잔상 프레임에서 MediaPipe가 지어낸 자세)
    반환: (T, 뼈 개수) True / False
    """
    max_len = max(1, int(round(JUMP_MAX_SEC * fps)))
    flipped = np.zeros((len(seq), len(BONE_CHAIN)), dtype=bool)
    for k in range(len(BONE_CHAIN)):
        parent, child = BONE_CHAIN[k]
        direction = seq[:, child] - seq[:, parent]
        direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        low_vis = np.minimum(vis[:, parent], vis[:, child]) < VIS_TH

        t = 1
        while t < len(seq) - 1:
            if angle_between(direction[t], direction[t - 1]) > JUMP_ANGLE:            # 1) 튀기 시작
                for e in range(t, min(len(seq) - 1, t + max_len)):
                    back = angle_between(direction[e + 1], direction[e]) > JUMP_ANGLE      # 1) 다시 튐
                    same = angle_between(direction[e + 1], direction[t - 1]) < JUMP_ANGLE  # 2) 원래 방향
                    if back and same:
                        if low_vis[t:e + 1].any():                                         # 3) 신뢰도 낮음
                            flipped[t:e + 1, k] = True
                        t = e
                        break
            t += 1
    return flipped


# [추가] ④ 튄 뼈를 앞뒤의 믿을 만한 방향·길이로 채우기
def fill_flipped_bones(seq, frames, flipped, fps):
    """
    튄 뼈: 앞뒤 프레임 중 튀지 않은 것들의 방향과 길이를 가우시안 가중 평균
    나머지 뼈: 원래 방향·길이 그대로 (부모가 옮겨졌으면 같이 따라감)
    몸통(어깨·골반)에서 바깥쪽 순서로 다시 쌓음
    """
    out = seq.copy()
    sigma = FILL_SIGMA_SEC * fps
    for k in range(len(BONE_CHAIN)):
        parent, child = BONE_CHAIN[k]
        bone = seq[:, child] - seq[:, parent]
        length = np.linalg.norm(bone, axis=1)
        direction = bone / length[:, None]
        for i in range(len(seq)):
            new_dir = direction[i]
            new_len = length[i]
            if flipped[i, k]:
                d = frames - frames[i]
                near = np.abs(d) <= 3 * sigma
                w = np.exp(-(d[near] ** 2) / (2 * sigma ** 2)) * (~flipped[near, k])   # 튄 프레임은 가중치 0
                if w.sum() > 0:
                    new_dir = (direction[near] * w[:, None]).sum(axis=0)
                    new_dir = new_dir / np.linalg.norm(new_dir)
                    new_len = (length[near] * w).sum() / w.sum()
            out[i, child] = out[i, parent] + new_dir * new_len
    return out



# [추가] 내 최종 후처리 F: 큰 인식 오류부터 고치고 → 떨림 → 바닥 (이 순서도 실험으로 정함)
def make_final(raw_seq, frames, fps, vis):
    seq = fill_flipped_frames(raw_seq, frames, find_flipped_frames(raw_seq, frames, fps))   # ④-0 몸 전체 뒤집힘
    seq = fill_flipped_bones(seq, frames, find_flipped_bones(seq, vis, fps), fps)           # ④ 팔다리 튐
    seq = smooth_motion(seq, frames, SMOOTH_SIGMA_SEC * fps)                                 # ① 스무딩 (σ 초 → 프레임)
    return create_height_corrected_target(seq, clamp=False, ground="lowest")                 # ② 바닥


def main():
    # paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    paths = [os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz") for name in PEOPLE]   # [수정] 사람 8명만
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        # raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_seq, frames = load_raw_keypoints(path)  # [수정] 프레임 번호도
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        np.save(os.path.join(OUT_DIR, f"{base}_frames.npy"), frames)   # [추가]
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        # [추가] 3) 과제3 최종 후처리 F (기말에서 쓰는 입력)
        video = VIDEO_OF.get(base, base)
        info = pd.read_csv(VIDEO_INFO_CSV)
        fps = float(info[info["name"] == video]["fps"].values[0])
        vis = load_visibility(path)
        final_seq = make_final(raw_seq, frames, fps, vis)
        np.save(os.path.join(OUT_DIR, f"{base}_F.npy"), final_seq)
        np.save(os.path.join(OUT_DIR, f"{base}_vis.npy"), vis)
        print(f"Saved F → {base}_F.npy ({fps:.2f} fps)")

        # [수정] Unity CSV 는 만들지 않음 (영상당 수십 MB)
        # OUTPUT_PATH = (
        #         os.path.join(OUT_DIR,
        #         f"{base}_target.csv")
        #     )
        # export_unity_csv(target_seq,OUTPUT_PATH)

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    # [수정] 이름을 줄 때만 재생
    if len(sys.argv) > 1:
        vis = PoseViser(fps=60)
        raw = np.load(os.path.join(OUT_DIR, f"{sys.argv[1]}_F.npy"))     # [수정] F 를 재생
        print(raw.shape)
        vis.play_sequence(raw)


if __name__ == "__main__":
    main()
