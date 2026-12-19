# [추가] 실패 분석 3 (12/17): 틀린 장면에서 본 차이를 키포인트로 확인 (failure_clips_dosu.py 그림을 보고 세운 가설)
#   입력 = 후처리 F (단위 m, y = 바닥 위 높이), visibility (_vis.npy), 학습 창 (data/dataset/window_X_cv.npy)
#   A. 입력 자체가 다른 동작처럼 생겼나 (데이터 쪽 / 모델 쪽 가르기): 틀린 구간의 3초 창마다 "가장 가까운 학습 창" 의 동작
#      거리 = 90프레임 × 33관절 평균 거리 (cm), 모델이 보는 입력 그대로. 학습 창 = 최종 모델과 같은 7명 (검증 사람이면 그 사람 뺌)
#      가장 가까운 창도 같은 오답 → 입력이 원래 그 동작과 닮음 (데이터 쪽) / 가장 가까운 창은 정답 → 모델이 못 씀 (모델 쪽)
#      기준: 검증 7명 각자를 같은 방법으로 (나머지 6명에서 찾기) → 보통은 얼마나 맞게 찾나
#   B. case1 1D3 ② 가설 "역광·어두운 옷이라 팔 키포인트를 못 잡음" → 팔 관절 visibility (0~1)
#   C. case3 9FJ ④ 가설 "다리를 ⑧ 처럼 크게 든다" → 두 발목 높이 차 95% (한 발을 든 정도, cm)
#   새 학습·예측 없음 (창 만들기는 p4 와 같은 함수)
# 실행: final_project 폴더에서  python scripts/check/failure_metrics_dosu.py  → results/failure/failure_metrics.txt
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p4_predict_dosu import load_raw_keypoints, create_sequences

OUT_DIR = ROOT / "results" / "failure"
DATA_DIR = ROOT / "data" / "dataset"
SOURCES = [("xDw", "dosu_xDwU9iR9fzg", "dosu_xDwU9iR9fzg"), ("3bq", "dosu_3bqXGMrfY4U", "dosu_3bqXGMrfY4U"),
           ("z43", "dosu_z43K8r7Vyg8_mid_wide", "dosu_z43K8r7Vyg8"), ("qrD-L", "dosu_qrDoX1XCsPs_L_wide", "dosu_qrDoX1XCsPs"),
           ("qrD-R", "dosu_qrDoX1XCsPs_R_wide", "dosu_qrDoX1XCsPs"), ("O8i", "dosu_O8iBqcw0Veo", "dosu_O8iBqcw0Veo"),
           ("9FJ", "dosu_9FJvLKJk2Sw", "dosu_9FJvLKJk2Sw"),
           ("1D3*", "dosu_1D3AEkrSjzQ", "dosu_1D3AEkrSjzQ"), ("self*", "dosu_self1216", "dosu_self1216")]   # * = 테스트
MOVES = ["Leg", "Arm", "Neck", "Chest", "Side", "Back-belly", "Trunk", "Arm-leg 1",
         "Whole-body", "Jump", "Arm-leg 2", "Breathing"]
ARM = [11, 12, 13, 14, 15, 16]                          # 어깨·팔꿈치·손목
# (이름, 보는 동작 1~12, 조각 (None = 전부), 모델이 틀린 쪽 동작들)
CASES = [("case1 1D3 ② Arm", "dosu_1D3AEkrSjzQ", 2, None, [4, 12]),
         ("case2 self1216 ⑥ Back-belly Q2·Q4", "dosu_self1216", 6, [2, 4], [3]),
         ("case3 9FJ ④ Chest", "dosu_9FJvLKJk2Sw", 4, None, [8])]


def spans(q, name, label, quarters=None):
    d = q[(q["source"] == name) & (q["label"] == label)]
    return d[d["quarter"].isin(quarters)] if quarters else d


def in_spans(t, d):
    m = np.zeros(len(t), bool)
    for r in d.itertuples():
        m |= (t >= r.start) & (t < r.end)
    return m


def nearest_moves(Xq, Xref, move_ref):
    """창마다 가장 가까운 학습 창의 동작 (0~11)"""
    R = Xref.reshape(len(Xref), 90, 33, 3)
    out = []
    for x in Xq.reshape(len(Xq), 90, 33, 3):
        d = np.sqrt(((R - x) ** 2).sum(axis=3)).mean(axis=(1, 2))
        out.append(move_ref[np.argmin(d)])
    return np.array(out)


def share(moves, keys):
    s = pd.Series(moves + 1).value_counts(normalize=True) * 100
    return ", ".join(f"{k:02d} {MOVES[k - 1]} {s.get(k, 0):.0f}%" for k in keys)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    units = pd.read_csv(DATA_DIR / "window_units_cv.csv", encoding="utf-8-sig")
    Xw = np.load(DATA_DIR / "window_X_cv.npy")
    mw = np.load(DATA_DIR / "window_move_cv.npy")
    test = pd.read_csv(ROOT / "results" / "test" / "E_win_frames.csv", encoding="utf-8-sig")
    val = pd.read_csv(ROOT / "results" / "sliding_val" / "E_win_seed71903002.csv", encoding="utf-8-sig")
    lines = ["실패 분석 3 — 틀린 장면 가설을 키포인트로 확인 (* = 테스트 영상)", ""]

    # A. 가장 가까운 학습 창
    lines.append("A. 틀린 구간의 창 (0.25초마다) → 가장 가까운 학습 창의 동작 (입력 자체가 무엇과 닮았나) vs 모델 예측 (seed 71903002)")
    for title, name, label, quarters, wrong in CASES:
        video = next(v for _, n, v in SOURCES if n == name)
        motion, t, fps, total = load_raw_keypoints(name, video)
        d = spans(q, name, label, quarters)
        centers = np.concatenate([np.arange(r.start, r.end, 0.25) for r in d.itertuples()])
        Xq, ok = create_sequences(motion, t, centers)
        ref = (units["source"] != name).values           # 그 사람 창은 빼고 (테스트 영상은 원래 없음)
        nn = nearest_moves(Xq, Xw[ref], mw[ref])
        f = (test[(test["source"] == name) & (test["model"] == 71903002)] if name in test["source"].values
             else val[val["source"] == name])
        frames = np.round(centers[ok] * fps).astype(int)
        pred = f.set_index("frame").loc[frames, "move_pred"].values
        keys = [label] + wrong
        lines.append(f"  {title} (창 {len(Xq)}개)")
        lines.append(f"    가장 가까운 학습 창: {share(nn, keys)}")
        lines.append(f"    모델 예측          : {share(pred, keys)}")
    # 기준: 검증 7명 각자의 같은 동작을 나머지 6명에서 찾으면
    lines.append("  기준 (검증 7명, 나머지 6명의 창에서 찾기): 가장 가까운 창이 같은 동작인 비율")
    for label, quarters, tag in [(2, None, "② Arm"), (6, [2, 4], "⑥ Back-belly Q2·Q4"), (4, None, "④ Chest")]:
        accs = []
        for who, name, _ in SOURCES[:7]:
            sel = (units["source"] == name) & (units["label"] == label)
            if quarters:
                sel &= units["pos"].isin(quarters)
            ref = (units["source"] != name).values
            accs.append(f"{who} {np.mean(nearest_moves(Xw[sel.values], Xw[ref], mw[ref]) == label - 1) * 100:.0f}")
        lines.append(f"    {tag:20s}: " + ", ".join(accs))
    lines.append("")

    # B, C
    info = pd.read_csv(ROOT / "data" / "dosu_video_info.csv")
    rows = []
    for who, name, video in SOURCES:
        fps = float(info[info["name"] == video]["fps"].iloc[0])
        F = np.load(ROOT / "data" / "processed" / f"{name}_F.npy")
        t = np.load(ROOT / "data" / "processed" / f"{name}_frames.npy") / fps
        V = np.load(ROOT / "data" / "processed" / f"{name}_vis.npy")
        m2 = in_spans(t, spans(q, name, 2))
        other = in_spans(t, q[(q["source"] == name) & (q["label"] != 2)])
        foot = np.abs(F[:, 27, 1] - F[:, 28, 1]) * 100
        rows.append({"who": who, "arm_vis_②": V[m2][:, ARM].mean(), "arm_vis_other_moves": V[other][:, ARM].mean(),
                     "foot_lift_④_cm": np.percentile(foot[in_spans(t, spans(q, name, 4))], 95),
                     "foot_lift_⑧_cm": np.percentile(foot[in_spans(t, spans(q, name, 8))], 95)})
    df = pd.DataFrame(rows).set_index("who").round(2)
    lines += ["B. case1 가설 '역광·어두운 옷 → 팔 키포인트를 못 잡음': 팔 관절 visibility (0~1)",
              df[["arm_vis_②", "arm_vis_other_moves"]].to_string(), "",
              "C. case3 가설 '9FJ 는 ④ 에서 다리를 ⑧ 처럼 든다': 두 발목 높이 차 95% (cm)",
              df[["foot_lift_④_cm", "foot_lift_⑧_cm"]].round(1).to_string(), ""]
    text = "\n".join(lines)
    (OUT_DIR / "failure_metrics.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
