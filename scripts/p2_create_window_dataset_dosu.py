# [추가] 12/16 "어긋난 창으로도 학습" 데이터셋 (p2_create_dataset_dosu.py 는 그대로 두고 따로 만듦)
# 왜: 실험 5 에서 실시간 예측 (3초 가운데 창, 매 프레임) 이 프레임별 48.5% (조각 단위 93.3%)
#     가설 확인 (scripts/check/sliding_offset_dosu.py): 창이 4분의 1 조각 가운데에서 어긋날수록 떨어짐 (87 → 29%)
#     → 학습 때 경계에 맞춘 조각만 봐서, 예측 때 보는 어긋난 창을 본 적이 없음
# 교수님 p2 도 원래 영상 전체를 창으로 잘라 학습함 (30프레임, 15씩 밀기). 여기서는 12/16 사용자와 하나씩 정한 대로:
#   1. 창 = p4 예측과 똑같은 창 (p4_predict_dosu.create_sequences: 가운데 ± 1.5초 → 3차 곡선 90프레임,
#      창 안에서 사람을 0.5초 넘게 놓쳤으면 안 씀). 학습 창과 예측 창이 같은 함수에서 나옴
#   2. 창 가운데 간격 = 0.25초 (영상 0초부터 0.25초마다; 4분의 1 조각 하나에 약 12개)
#   3. 라벨 = E 그대로, 창 가운데 프레임 기준: 동작 = 가운데가 속한 동작, pos = 가운데가 속한 조각 (1~4)
#      → p3 의 E 규칙으로 세부 라벨 (1·3번째 조각 = 0, 2·4번째 = 1, ⑤⑦⑨ 는 창 안에서 머리가 기운 방향)
#   4. 동작 경계에 걸친 창도 넣음 (옆 동작·쉬는 구간이 섞여도 가운데 라벨). 가운데가 라벨 없는 구간이면 안 씀
#      가운데가 어느 동작인지 = sliding_val_dosu.frame_truth 와 같은 규칙 (동작 구간이 겹치는 0.03초는 뒤 동작)
#   학습·검증 6묶음 (cv) 만 만듦. 테스트 1D3·self1216 은 만들지 않음 (학습·설정 고르기에 안 씀)
# 실행: final_project 폴더에서  python scripts/p2_create_window_dataset_dosu.py   (먼저 p1_2, p2)
#       → data/dataset/window_X_cv.npy, _move_cv.npy, _pos_cv.npy, _group_cv.npy, _units_cv.csv
#         (p3 의 라벨 실험 이름 E_win 이 이 파일을 씀)
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset_dosu import PEOPLE, N_FRAMES
from p4_predict_dosu import load_raw_keypoints, create_sequences, HALF   # 예측과 같은 창

DATA_DIR = ROOT / "data" / "dataset"
STRIDE_SEC = 0.25             # 창 가운데 간격


def centre_labels(q, centers):
    """창 가운데마다: 동작 번호 (1~12, 없으면 0), 몇 번째 반복인지, 몇 번째 조각인지 (1~4), 창이 동작 안에 다 들어가는지
    조각을 (동작, 반복, 조각) 순서로 덮어씀 → 동작 구간은 sliding_val_dosu.frame_truth 와 똑같이 나옴"""
    label, occ, pos = np.zeros(len(centers), int), np.zeros(len(centers), int), np.zeros(len(centers), int)
    inside = np.zeros(len(centers), bool)
    for (lab, oc), g in q.sort_values(["label", "occurrence", "quarter"]).groupby(["label", "occurrence"]):
        ms, me = g["start"].min(), g["end"].max()
        for r in g.itertuples():
            m = (centers >= r.start) & (centers < r.end)
            label[m], occ[m], pos[m] = lab, oc, r.quarter
            inside[m] = (centers[m] - HALF >= ms) & (centers[m] + HALF <= me)
    return label, occ, pos, inside


def build_window_dataset():
    quarters = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    cv_groups = json.load(open(DATA_DIR / "groups.json", encoding="utf-8"))["cv"]   # p3 의 묶음 번호와 같은 순서
    X_all, rows = [], []
    for name, video, group, split in PEOPLE:
        if split != "cv":
            continue
        motion, t, fps, total = load_raw_keypoints(name, video)
        centers = np.arange(int(total / fps / STRIDE_SEC) + 1) * STRIDE_SEC
        label, occ, pos, inside = centre_labels(quarters[quarters["source"] == name], centers)
        has = label > 0
        X, ok = create_sequences(motion, t, centers[has])
        c = centers[has]
        print(f"{name:28s}: 가운데가 동작 안인 창 {has.sum():4d}개 → 쓸 수 있는 창 {ok.sum():4d}개 "
              f"(사람을 놓쳐서 뺀 창 {(~ok).sum()}개), 경계에 걸친 창 {(~inside[has][ok]).sum()}개")
        X_all.append(X)
        g_idx = cv_groups.index(group)
        for ci, lab, oc, p, ins in zip(c[ok], label[has][ok], occ[has][ok], pos[has][ok], inside[has][ok]):
            rows.append([name, group, g_idx, int(lab), int(oc), int(p), ci, ci - HALF, ci + HALF, bool(ins)])

    units = pd.DataFrame(rows, columns=["source", "group", "group_idx", "label", "occurrence", "pos",
                                        "center", "start", "end", "inside"])
    X = np.concatenate(X_all).astype(np.float32)
    np.save(DATA_DIR / "window_X_cv.npy", X)
    np.save(DATA_DIR / "window_move_cv.npy", (units["label"].values - 1).astype(np.int64))
    np.save(DATA_DIR / "window_pos_cv.npy", units["pos"].values.astype(np.int64))
    np.save(DATA_DIR / "window_group_cv.npy", units["group_idx"].values.astype(np.int64))
    units.drop(columns="group_idx").to_csv(DATA_DIR / "window_units_cv.csv", index=False, encoding="utf-8-sig")
    print(f"\n창 {len(X)}개 → 모양 {X.shape} | 동작별 {np.bincount(units['label'].values - 1, minlength=12).tolist()}")
    print(f"묶음별 {units.groupby('group', sort=False).size().to_dict()}")
    print(f"경계에 걸친 창 {(~units['inside']).sum()}개 ({(~units['inside']).mean() * 100:.0f}%)")


if __name__ == "__main__":
    build_window_dataset()
