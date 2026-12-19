# [추가] 실시간 예측 (scripts/p4_predict_dosu.py) 을 검증 6묶음에서 확인. 테스트 1D3·self1216 은 안 씀
# 확인할 것: "경계를 모르면 얼마나 잃나"
#   = 프레임별 12동작 정답률  vs  조각 단위 12동작 점수 (경계를 알고 잘라 넣었을 때, E = 93.3%)
#   모델 = p3 cv 의 모델 (checkpoints/val_cv/<V>_seed<s>/val_<묶음>.pth = 그 사람을 빼고 학습한 최고 시점)
#   그 사람 영상 전체를 매 프레임 예측 (3초 창, 가운데) → 라벨이 있는 프레임만 채점
#   정답 = data/dosu_labels_quarters.csv 의 동작 구간 (1번째 조각 시작 ~ 4번째 조각 끝)
#          동작 사이·영상 처음과 끝처럼 라벨이 없는 프레임은 정답이 없어서 뺌
#   점수 = 묶음마다 프레임별 정답률 → 6묶음 평균 (시드마다) → 시드 3개 평균 ± 편차 (val_cv_summary_dosu.py 와 같은 방법)
#   예측이 없는 프레임 (창 안에서 사람을 0.5초 넘게 놓침) 은 점수에서 빼고 수만 따로 셈
#   [12/16] E_win (어긋난 창으로 학습): 같은 방법으로 채점. 비교 기준 = E (조각으로 학습) 의 프레임별 점수 (실험 5, 48.5%)
#           E_win 의 summary.json 점수는 조각 단위가 아니라 "검증 창 (0.25초마다)" 점수 → 표에 그 이름으로 씀
# 실행: final_project 폴더에서  python scripts/check/sliding_val_dosu.py [V]   (기본 E, 먼저 p3 cv <V>)
#       → results/sliding_val/<V>_seed<s>.csv (프레임별 예측), <V>_per_person.csv, <V>_summary.txt
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset_dosu import PEOPLE
from p3_train_mlp_dosu import ActionMLP, VARIANTS, SEEDS, N_MOVES
from p4_predict_dosu import load_raw_keypoints, create_sequences, predict_frames

CKPT_DIR = ROOT / "checkpoints" / "val_cv"
CV_DIR = ROOT / "results" / "val_cv"
OUT_DIR = ROOT / "results" / "sliding_val"
CHUNK = 1000                  # 창을 1000개씩 만들어 예측 (영상 전체를 한 번에 만들면 메모리가 너무 큼)


def frame_truth(quarters, name, times):
    """프레임마다 정답 동작 (0~11), 라벨이 없으면 -1"""
    q = quarters[quarters["source"] == name]
    spans = q.groupby(["label", "occurrence"]).agg(start=("start", "min"), end=("end", "max")).reset_index()
    truth = np.full(len(times), -1)
    for r in spans.itertuples():
        truth[(times >= r.start) & (times < r.end)] = r.label - 1
    return truth


def pm(s):
    """평균 ± 편차 (%)"""
    return f"{s.mean() * 100:.1f} ± {s.std(ddof=1) * 100:.1f}"


def frame_scores(f):
    """프레임별 예측 (시드 하나) → 묶음마다 라벨 프레임 수, 예측 없는 수, 프레임별 정답률"""
    rows = []
    for g, d in f[f["move_true"] >= 0].groupby("group", sort=False):
        has = d[d["move_pred"] >= 0]
        rows.append({"group": g, "n_label_frames": len(d), "n_no_pred": len(d) - len(has),
                     "frame_acc": (has["move_true"] == has["move_pred"]).mean()})
    return rows


def main(variant="E"):
    unit_type, num_classes, _ = VARIANTS[variant]
    score_name = "검증 창 (0.25초마다, 경계 모름)" if unit_type == "window" else "조각 단위 (경계 앎)"   # summary.json 점수가 무엇인지
    base = "E" if variant != "E" and all((OUT_DIR / f"E_seed{s}.csv").exists() for s in SEEDS) else None   # 비교 기준
    per_move = num_classes // N_MOVES
    quarters = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = {s: [] for s in SEEDS}
    for name, video, group, split in PEOPLE:
        if split != "cv":
            continue
        models = {}
        for s in SEEDS:
            m = ActionMLP(num_classes=num_classes)
            m.load_state_dict(torch.load(CKPT_DIR / f"{variant}_seed{s}" / f"val_{group}.pth",
                                         map_location="cpu", weights_only=True))
            models[s] = m
        motion, t, fps, total = load_raw_keypoints(name, video)
        times = np.arange(total) / fps                   # 매 프레임
        truth = frame_truth(quarters, name, times)
        pred = {s: np.full(total, -1) for s in SEEDS}
        conf = {s: np.full(total, np.nan) for s in SEEDS}
        for idx in np.array_split(np.arange(total), int(np.ceil(total / CHUNK))):
            X, ok = create_sequences(motion, t, times[idx])
            for s in SEEDS:
                p, c = predict_frames(models[s], X, per_move)
                pred[s][idx[ok]], conf[s][idx[ok]] = p, c
        for s in SEEDS:
            frames[s].append(pd.DataFrame({"source": name, "group": group, "frame": np.arange(total),
                                           "time": times.round(3), "move_true": truth,
                                           "move_pred": pred[s], "conf": conf[s].round(4)}))
        print(f"{name}: 프레임 {total}개, 라벨 있는 프레임 {np.sum(truth >= 0)}개, 예측 없는 프레임 {np.sum(pred[SEEDS[0]] < 0)}개")

    rows = []
    for s in SEEDS:
        f = pd.concat(frames[s], ignore_index=True)
        f.to_csv(OUT_DIR / f"{variant}_seed{s}.csv", index=False, encoding="utf-8-sig")
        base_acc = {}
        if base:                                         # 같은 시드의 E 프레임별 점수 (이미 저장된 csv)
            base_acc = {r["group"]: r["frame_acc"] for r in
                        frame_scores(pd.read_csv(OUT_DIR / f"{base}_seed{s}.csv", encoding="utf-8-sig"))}
        for r in frame_scores(f):
            g = r["group"]
            unit = json.load(open(CV_DIR / f"{variant}_seed{s}" / f"val_{g}" / "summary.json", encoding="utf-8"))
            rows.append({"seed": s, "person": g[:3], "n_label_frames": r["n_label_frames"], "n_no_pred": r["n_no_pred"],
                         "frame_acc": r["frame_acc"], "unit_acc": unit["best_val_acc_move"],
                         "base_acc": base_acc.get(g, np.nan)})
    df = pd.DataFrame(rows)

    per_seed = df.groupby("seed")[["unit_acc", "frame_acc", "base_acc"]].mean()
    per_seed["diff"] = per_seed["frame_acc"] - per_seed["unit_acc"]
    per_seed["gain"] = per_seed["frame_acc"] - per_seed["base_acc"]
    per_person = df.groupby("person", sort=False).agg(
        unit=("unit_acc", pm), frame=("frame_acc", pm),
        diff=("frame_acc", lambda x: f"{(x.values - df.loc[x.index, 'unit_acc'].values).mean() * 100:+.1f}"),
        n_label_frames=("n_label_frames", "first"), n_no_pred=("n_no_pred", "first"))
    per_person.columns = [score_name, "프레임별 (경계 모름)", "차이", "라벨 프레임 수", "예측 없음"]
    if base:
        per_person.insert(2, f"{base} 프레임별 (기준)", df.groupby("person", sort=False)["base_acc"].agg(pm))
    per_person.to_csv(OUT_DIR / f"{variant}_per_person.csv", encoding="utf-8-sig")

    lines = [f"실시간 예측 검증 ({variant}, 3초 창 가운데, 매 프레임) — 검증 6묶음 × 시드 3개, 테스트 영상 안 씀", "",
             "표 1. 전체 (6묶음 평균 → 시드 3개 평균 ± 편차, %)",
             f"  {score_name} 12동작 : {pm(per_seed['unit_acc'])}",
             f"  프레임별 12동작 (경계 모름)  : {pm(per_seed['frame_acc'])}",
             f"  차이 (프레임별 − 위 점수)   : {per_seed['diff'].mean() * 100:+.1f} ± {per_seed['diff'].std(ddof=1) * 100:.1f}"]
    if base:
        lines += [f"  {base} 프레임별 12동작 (기준)  : {pm(per_seed['base_acc'])}",
                  f"  나아진 만큼 ({variant} − {base})    : {per_seed['gain'].mean() * 100:+.1f} ± {per_seed['gain'].std(ddof=1) * 100:.1f}"]
    lines += ["", "표 2. 사람(검증 묶음)별 (시드 3개 평균 ± 편차, %)", per_person.to_string(), ""]
    (OUT_DIR / f"{variant}_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "E")
