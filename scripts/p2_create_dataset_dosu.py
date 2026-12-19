# [추가] 교수님 p2 복사본 (국군도수체조). 바꾼 곳은 [추가] / [수정] 표시
# 교수님 p2: 영상 하나 = 동작 하나 → 영상 전체를 30프레임씩 잘라 샘플을 만듦 (프레임 기준)
# 여기서는 [수정] "라벨 단위 하나 = 샘플 하나" 로 만들고, 단위마다 길이를 같게 맞춤 (시간 정규화)
#   - 라벨 단위 3종류 (사람이 찍은 동작 라벨 + data/dosu_labels_quarters.csv 의 4분의 1 경계)
#       move    = 동작 구간 전체 (약 12초)            → 라벨 실험 A
#       half    = 2분의 1 = 세트 (Q1+Q2, Q3+Q4, 약 6초) → 라벨 실험 B
#       quarter = 4분의 1 (약 3초)                     → 라벨 실험 C, D
#   - 단위 하나를 N_FRAMES 프레임으로 늘이거나 줄임 → 영상 fps, 사람 속도, 동작마다 다른 길이가 모두 같아짐
#     보간 = 3차 곡선 (cubic spline), N_FRAMES = 90  ← scripts/check/interp_exp_dosu.py (results/interp_exp/) 로 정함:
#       줄였다 되돌렸을 때 3차 곡선이 가장 적게 잃음, 90프레임이면 세 종류 단위 모두 1cm 안쪽 (동작 전체 0.83cm)
#   - 입력 = p1_2 의 과제3 후처리 F (_F.npy), 시각 = 프레임 번호 / fps
#   - 나누기: 테스트 = 1D3AEkrSjzQ 하나, 학습·검증 = 나머지 영상 6개 (qrDoX 왼쪽·오른쪽은 같은 영상이라 같은 묶음)
#     (가이드: 학습·검증은 영상 단위로 분할, 테스트 영상은 학습·검증에 안 씀)
# 실행: final_project 폴더에서  python scripts/p2_create_dataset_dosu.py   (먼저 p1_2_post_processing_dosu.py)
#       → data/dataset/<단위>_X_cv.npy, _move_cv.npy, _pos_cv.npy, _group_cv.npy, _units_cv.csv (테스트는 _test)
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# SEQ_LENGTH = 30
# STRIDE = 15
N_FRAMES = 90                 # [수정] 단위 하나를 90프레임으로 (보간 실험으로 정함)
MAX_GAP_SEC = 0.5             # [추가] 단위 안에서 사람을 0.5초 넘게 놓쳤으면 그 단위는 안 씀 (보간으로 채우기엔 너무 김)

# [추가] 사람 (키포인트 이름, 영상 이름, 묶음 = 영상, 나누기)
PEOPLE = [("dosu_xDwU9iR9fzg", "dosu_xDwU9iR9fzg", "xDwU9iR9fzg", "cv"),
          ("dosu_3bqXGMrfY4U", "dosu_3bqXGMrfY4U", "3bqXGMrfY4U", "cv"),
          ("dosu_z43K8r7Vyg8_mid_wide", "dosu_z43K8r7Vyg8", "z43K8r7Vyg8", "cv"),
          ("dosu_qrDoX1XCsPs_L_wide", "dosu_qrDoX1XCsPs", "qrDoX1XCsPs", "cv"),
          ("dosu_qrDoX1XCsPs_R_wide", "dosu_qrDoX1XCsPs", "qrDoX1XCsPs", "cv"),
          ("dosu_O8iBqcw0Veo", "dosu_O8iBqcw0Veo", "O8iBqcw0Veo", "cv"),
          ("dosu_1D3AEkrSjzQ", "dosu_1D3AEkrSjzQ", "1D3AEkrSjzQ", "test"),
          ("dosu_9FJvLKJk2Sw", "dosu_9FJvLKJk2Sw", "9FJvLKJk2Sw", "cv")]
MOVES = ["다리운동", "팔운동", "목운동", "가슴운동", "옆구리운동", "등배운동", "몸통운동", "팔다리운동1", "온몸운동",
         "뜀뛰기운동", "팔다리운동2", "숨쉬기운동"]
# [추가] 단위 종류: 이름 → 4분의 1 묶음 (pos = 동작 안에서 몇 번째 단위인지, 1부터)
UNIT_TYPES = {"move": [[1, 2, 3, 4]], "half": [[1, 2], [3, 4]], "quarter": [[1], [2], [3], [4]]}


def normalize_unit(t, motion, start, end):
    """[추가] start~end 의 자세를 N_FRAMES 개 같은 간격 시각으로 (3차 곡선). 쓸 수 없으면 None"""
    keep = (t >= start) & (t < end)
    ts, ps = t[keep], motion[keep]
    if len(ts) < 10:
        return None, 0
    gaps = np.diff(np.r_[start, ts, end])
    if gaps.max() > MAX_GAP_SEC:
        return None, gaps.max()
    t_new = np.linspace(ts[0], ts[-1], N_FRAMES)
    out = CubicSpline(ts, ps.reshape(len(ps), 99), axis=0)(t_new)
    return out.astype(np.float32), gaps.max()


def build_dataset():
    quarters = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    info = pd.read_csv(ROOT / "data" / "dosu_video_info.csv")
    groups = {"cv": [], "test": []}
    out = {(u, s): {"X": [], "move": [], "pos": [], "group": [], "rows": []} for u in UNIT_TYPES for s in ("cv", "test")}
    skipped = []

    for name, video, group, split in PEOPLE:
        motion = np.load(INPUT_DIR / f"{name}_F.npy")
        fps = float(info[info["name"] == video]["fps"].values[0])
        t = np.load(INPUT_DIR / f"{name}_frames.npy") / fps
        if group not in groups[split]:
            groups[split].append(group)
        g_idx = groups[split].index(group)
        q = quarters[quarters["source"] == name]
        for (move, occ), g in q.groupby(["label", "occurrence"]):
            g = g.set_index("quarter")
            for utype, parts in UNIT_TYPES.items():
                for pos, part in enumerate(parts, start=1):
                    start, end = g.loc[part[0], "start"], g.loc[part[-1], "end"]
                    x, gap = normalize_unit(t, motion, start, end)
                    if x is None:
                        skipped.append([name, utype, int(move), int(occ), pos, round(start, 2), round(gap, 2)])
                        continue
                    o = out[(utype, split)]
                    o["X"].append(x)
                    o["move"].append(int(move) - 1)
                    o["pos"].append(pos)
                    o["group"].append(g_idx)
                    o["rows"].append([name, group, int(move), int(occ), pos, round(start, 2), round(end, 2)])

    for (utype, split), o in out.items():
        np.save(OUTPUT_DIR / f"{utype}_X_{split}.npy", np.asarray(o["X"], dtype=np.float32))
        np.save(OUTPUT_DIR / f"{utype}_move_{split}.npy", np.asarray(o["move"], dtype=np.int64))
        np.save(OUTPUT_DIR / f"{utype}_pos_{split}.npy", np.asarray(o["pos"], dtype=np.int64))
        np.save(OUTPUT_DIR / f"{utype}_group_{split}.npy", np.asarray(o["group"], dtype=np.int64))
        pd.DataFrame(o["rows"], columns=["source", "group", "label", "occurrence", "pos", "start", "end"]) \
            .to_csv(OUTPUT_DIR / f"{utype}_units_{split}.csv", index=False, encoding="utf-8-sig")
        print(f"{utype:8s} {split:4s}: 샘플 {len(o['X']):4d}개 → 모양 ({len(o['X'])}, {N_FRAMES}, 99) | 동작별 {np.bincount(np.asarray(o['move']), minlength=12).tolist()}")
    pd.DataFrame(skipped, columns=["source", "unit", "label", "occurrence", "pos", "start", "max_gap_s"]) \
        .to_csv(OUTPUT_DIR / "skipped_units.csv", index=False, encoding="utf-8-sig")
    print(f"사람을 {MAX_GAP_SEC}초 넘게 놓쳐서 뺀 단위: {len(skipped)}개", [s[:3] for s in skipped][:10])

    with open(OUTPUT_DIR / "groups.json", "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump({f"{i + 1:02d}_{m}": i for i, m in enumerate(MOVES)}, f, indent=2, ensure_ascii=False)
    print("\nDataset created successfully!")


if __name__ == "__main__":
    build_dataset()
