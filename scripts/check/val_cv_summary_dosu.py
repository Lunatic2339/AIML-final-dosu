# [추가] (가) 돌아가며 검증 결과 정리 (p3_train_mlp_dosu.py cv 다음에 실행)
# 확인할 가설: "(나) 에서 점수가 천장에 붙은 건 검증으로 뽑힌 3bq 가 쉬운 사람이라서"
#   표 1. 실험별 (라벨 A~E, 반복 횟수 _ep60 등): 6묶음 점수의 평균 (시드마다) → 시드 3개 평균 ± 편차
#   표 2. 사람(묶음)별 12동작 검증 점수 (시드 3개 평균 ± 편차) → 3bq 만 높은지
#   확인: (가) 에서 3bq 를 검증으로 쓴 경우 = (나) 와 똑같은 학습이므로 점수가 같아야 함
# 실행: final_project 폴더에서  python scripts/check/val_cv_summary_dosu.py
#       → results/val_cv/summary.txt, variant_table.csv, per_person.csv
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
CV_DIR = ROOT / "results" / "val_cv"
FIXED_DIR = ROOT / "results" / "val_fixed"
# 돌린 실험 이름 = 결과 폴더 이름에서 _seed<시드> 를 뗀 것 (A, B, ..., E, E_ep60 ...)
# [12/16] E_win 은 검증 점수가 조각 단위가 아니라 창 단위라 이 표와 비교가 안 됨 → 뺌 (scripts/check/sliding_val_dosu.py 에서 봄)
VARIANTS = sorted({d.name.rsplit("_seed", 1)[0] for d in CV_DIR.glob("*_seed*") if d.is_dir()} - {"E_win"},
                  key=lambda n: (n[0], len(n), n))
SEEDS = [71903002, 20220584, 20030107]
MOVES = ["다리", "팔", "목", "가슴", "옆구리", "등배", "몸통", "팔다리1", "온몸", "뜀뛰기", "팔다리2", "숨쉬기"]


def pm(s):
    """평균 ± 편차 (%)"""
    return f"{s.mean() * 100:.1f} ± {s.std(ddof=1) * 100:.1f}"


def main():
    rows = []
    for v in VARIANTS:
        for s in SEEDS:
            for f in sorted((CV_DIR / f"{v}_seed{s}").glob("val_*/summary.json")):
                rows.append({**json.load(open(f, encoding="utf-8")), "exp": v})
    df = pd.DataFrame(rows)
    df["person"] = df["val_group"].str[:3]
    people = list(dict.fromkeys(df["person"]))
    lines = []

    # 표 1. 라벨 실험별
    per_seed = df.groupby(["exp", "seed"])[["best_val_acc_move", "val_acc_at_best", "train_acc_at_best"]].mean()
    t1 = pd.DataFrame({
        "12동작 검증 점수": per_seed["best_val_acc_move"].groupby("exp").apply(pm),
        "세부 라벨 검증 점수": per_seed["val_acc_at_best"].groupby("exp").apply(pm),
        "학습 점수": per_seed["train_acc_at_best"].groupby("exp").apply(pm),
        "최고 시점 (평균)": df.groupby("exp")["best_epoch"].mean().round(1),
        "사람별 최저~최고": df.groupby(["exp", "person"])["best_val_acc_move"].mean().groupby("exp")
                         .apply(lambda x: f"{x.min() * 100:.1f} ~ {x.max() * 100:.1f}"),
    })
    t1 = t1.loc[VARIANTS]
    t1.to_csv(CV_DIR / "variant_table.csv", encoding="utf-8-sig")
    lines += ["표 1. 실험별 (6묶음 평균 → 시드 3개 평균 ± 편차, %)", t1.to_string(), ""]

    # 표 2. 사람별 12동작 검증 점수
    t2 = df.groupby(["person", "exp"])["best_val_acc_move"].apply(pm).unstack()[VARIANTS].loc[people]
    t2["n_val (A/B/C·D)"] = [
        "/".join(str(df[(df.person == p) & (df.exp == v)]["n_val"].iloc[0]) for v in ["A", "B", "C"] if v in VARIANTS) for p in people]
    t2.to_csv(CV_DIR / "per_person.csv", encoding="utf-8-sig")
    lines += ["표 2. 사람(검증 묶음)별 12동작 검증 점수 (시드 3개 평균 ± 편차, %)", t2.to_string(), ""]

    # 표 3. 세부 라벨이 동작마다 2개인 실험 (D, E): 동작을 맞힌 조각 중 세부(앞/뒤 반쪽 또는 기운 방향)까지 맞힌 %
    two = [v for v in VARIANTS if v[0] in ("D", "E")]
    if two:
        t3 = {}
        for v in two:
            p = pd.concat([pd.read_csv(f, encoding="utf-8-sig")
                           for f in CV_DIR.glob(f"{v}_seed*/val_*/val_predictions.csv")])
            p = p[p.move_true == p.move_pred]
            t3[v] = ((p.y_true % 2) == (p.y_pred % 2)).groupby(p.label).mean().mul(100).round(1)
        t3 = pd.DataFrame(t3)
        t3.index = [f"{i:02d} {MOVES[i - 1]}" for i in t3.index]
        t3.to_csv(CV_DIR / "sub_label_by_move.csv", encoding="utf-8-sig")
        lines += ["표 3. 동작별 세부 라벨 점수 (동작을 맞힌 조각 중, 6묶음 × 시드 3개 합침, %)",
                  "     D = 앞/뒤 반쪽, E = ⑤⑦⑨ 만 기운 방향 (나머지는 D 와 같음)", t3.to_string(), ""]

    # 확인: (가) 의 3bq = (나)
    same = []
    for v in VARIANTS:
        for s in SEEDS:
            if not (FIXED_DIR / f"{v}_seed{s}" / "summary.json").exists():   # (나) 는 A~D 만 돌림
                continue
            fixed = json.load(open(FIXED_DIR / f"{v}_seed{s}" / "summary.json", encoding="utf-8"))
            cv = df[(df.exp == v) & (df.seed == s) & (df.val_group == fixed["val_group"])].iloc[0]
            same.append(abs(cv["best_val_acc_move"] - fixed["best_val_acc_move"]) < 1e-9
                        and cv["best_epoch"] == fixed["best_epoch"])
    lines += [f"확인: (가) 에서 3bq 를 검증으로 쓴 12번 = (나) 12번과 점수·최고 시점이 같음 → {sum(same)}/{len(same)}"]

    text = "\n".join(lines)
    print(text)
    (CV_DIR / "summary.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
