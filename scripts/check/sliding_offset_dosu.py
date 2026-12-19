# [추가] 가설 확인: "실시간 예측 (3초 가운데 창) 이 48.5% 로 떨어진 건 창이 4분의 1 조각과 어긋나서"
#   이미 돌린 프레임별 예측 (results/sliding_val/<V>_seed<s>.csv, sliding_val_dosu.py) 을 나눠서 봄. 학습·예측 새로 안 함
#   어긋난 정도 = 프레임 시각이 그 프레임이 속한 조각의 가운데에서 몇 초 떨어졌나
#                 (창 가운데 = 프레임 시각 → 0초면 창이 조각과 거의 겹침, 1.5초면 창이 조각 경계에서 시작)
#   다른 설명 따로 보기: 창이 동작 경계에 걸쳐 두 동작이 섞여서 틀리는 것
#     한 동작 안 = 창 (t−1.5 ~ t+1.5) 이 동작 구간 (1번째 조각 시작 ~ 4번째 조각 끝) 안에 다 들어감
#     경계에 걸침 = 그 밖 (동작 처음·끝 1.5초)
#   → 한 동작 안에서도 어긋날수록 떨어지면 "섞여서" 가 아니라 "어긋나서"
#   점수 = 시드마다 6묶음 프레임을 합쳐 칸별 정답률 → 시드 3개 평균 ± 편차
# 실행: final_project 폴더에서  python scripts/check/sliding_offset_dosu.py [V]   (기본 E, 먼저 sliding_val_dosu.py)
#       → results/sliding_val/<V>_offset.png, <V>_offset.txt, <V>_offset.csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.stdout.reconfigure(errors="replace")   # 윈도우 기본 인코딩(cp949)으로 출력을 파일·파이프에 보내도 멈추지 않게
OUT_DIR = ROOT / "results" / "sliding_val"
SEEDS = [71903002, 20220584, 20030107]
HALF = 1.5                                               # p4 의 창 앞뒤 1.5초
EDGES = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, np.inf]
BIN_NAMES = ["0-0.25", "0.25-0.5", "0.5-0.75", "0.75-1", "1-1.25", "1.25-1.5", "1.5+"]
BLUE, ORANGE = "#257de0", "#f47230"                      # 범주 색 1·2번 (고정 순서)
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"


def add_position(f, quarters):
    """라벨 있는 프레임마다: 속한 조각 가운데에서 떨어진 초, 창이 한 동작 안에 다 들어가는지"""
    f = f[(f["move_true"] >= 0) & (f["move_pred"] >= 0)].copy()
    f["offset"] = np.nan
    f["inside"] = False
    for name, q in quarters.groupby("source"):
        idx = f.index[f["source"] == name]
        if len(idx) == 0:
            continue
        t = f.loc[idx, "time"].values
        offset, inside = np.full(len(t), np.nan), np.zeros(len(t), bool)
        for (_, _), g in q.groupby(["label", "occurrence"]):
            ms, me = g["start"].min(), g["end"].max()
            for r in g.itertuples():
                m = (t >= r.start) & (t < r.end)
                offset[m] = np.abs(t[m] - (r.start + r.end) / 2)
                inside[m] = (t[m] - HALF >= ms) & (t[m] + HALF <= me)
        f.loc[idx, "offset"], f.loc[idx, "inside"] = offset, inside
    f["bin"] = pd.cut(f["offset"], EDGES, right=False, labels=BIN_NAMES)
    f["correct"] = f["move_true"] == f["move_pred"]
    return f


def main(variant="E"):
    quarters = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    rows = []
    for s in SEEDS:
        f = add_position(pd.read_csv(OUT_DIR / f"{variant}_seed{s}.csv", encoding="utf-8-sig"), quarters)
        for (b, ins), d in f.groupby(["bin", "inside"], observed=True):
            rows.append({"seed": s, "bin": b, "where": "inside one move" if ins else "crosses move boundary",
                         "n": len(d), "acc": d["correct"].mean()})
        for ins, d in f.groupby("inside"):
            rows.append({"seed": s, "bin": "all", "where": "inside one move" if ins else "crosses move boundary",
                         "n": len(d), "acc": d["correct"].mean()})
        rows.append({"seed": s, "bin": "all", "where": "all", "n": len(f), "acc": f["correct"].mean()})
        for b, d in f.groupby("bin", observed=True):
            rows.append({"seed": s, "bin": b, "where": "all", "n": len(d), "acc": d["correct"].mean()})
    df = pd.DataFrame(rows)
    t = df.groupby(["where", "bin"], sort=False).agg(n=("n", "first"), acc=("acc", "mean"), sd=("acc", "std")).reset_index()
    t["acc"], t["sd"] = (t["acc"] * 100).round(1), (t["sd"] * 100).round(1)
    t.to_csv(OUT_DIR / f"{variant}_offset.csv", index=False, encoding="utf-8-sig")

    order = {b: i for i, b in enumerate(BIN_NAMES + ["all"])}
    lines = [f"가설 확인 ({variant}, 3초 가운데 창) — 프레임이 속한 조각의 가운데에서 몇 초 떨어졌나별 12동작 정답률",
             "시드마다 6묶음 프레임 합침 → 시드 3개 평균 ± 편차 (%), n = 프레임 수 (시드 하나 기준)", ""]
    for w in ["all", "inside one move", "crosses move boundary"]:
        tw = t[t["where"] == w].sort_values("bin", key=lambda x: x.map(order))
        lines.append(f"[{w}]")
        lines += [f"  {b:>9s} 초: {a:5.1f} ± {sd:3.1f}   (n = {n})" for b, a, sd, n in zip(tw["bin"], tw["acc"], tw["sd"], tw["n"])]
        lines.append("")
    (OUT_DIR / f"{variant}_offset.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # 그림: 왼쪽 = 어긋난 정도별 정답률 (한 동작 안 / 경계에 걸침), 오른쪽 = 프레임이 어느 칸에 얼마나 있나
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(BIN_NAMES))
    for w, color, dy in [("inside one move", BLUE, 3), ("crosses move boundary", ORANGE, -3)]:   # dy = 첫 점 숫자 겹침 방지
        tw = t[(t["where"] == w) & (t["bin"] != "all")].set_index("bin").reindex(BIN_NAMES)
        ok = tw["n"].fillna(0).values >= 200                # 프레임이 너무 적은 칸은 안 그림
        ax.errorbar(x[ok], tw["acc"].values[ok], yerr=tw["sd"].values[ok], color=color, linewidth=2,
                    marker="o", markersize=7, markeredgecolor="white", markeredgewidth=2, capsize=0, label=w)
        last = np.where(ok)[0][-1]
        ax.text(x[last] + 0.12, tw["acc"].values[last], f"{tw['acc'].values[last]:.0f}", color=INK, fontsize=9, va="center")
        first = np.where(ok)[0][0]
        ax.text(x[first] - 0.12, tw["acc"].values[first] + dy, f"{tw['acc'].values[first]:.0f}", color=INK, fontsize=9,
                va="center", ha="right")
    ax.axhline(93.3, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(BIN_NAMES) - 0.6, 94.5, "boundary known (unit-level) 93.3", color=MUTED, fontsize=9, ha="right")
    ax.set_xticks(x, BIN_NAMES)
    ax.set_xlabel("distance of frame from its quarter's centre (s)", color=MUTED, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_title("12-move frame accuracy (%)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower left")

    ta = t[(t["where"] == "all") & (t["bin"] != "all")].set_index("bin").reindex(BIN_NAMES)
    share = ta["n"].values / ta["n"].sum() * 100
    ax2.bar(x, share, color=BLUE, width=0.7, edgecolor="white", linewidth=2)
    for xi, v in zip(x, share):
        ax2.text(xi, v + 0.6, f"{v:.0f}", color=INK, fontsize=9, ha="center")
    ax2.set_ylim(0, share.max() + 3)
    ax2.set_xticks(x, BIN_NAMES, fontsize=8)
    ax2.set_xlabel("distance of frame from its quarter's centre (s)", color=MUTED, fontsize=9)
    ax2.set_title("Share of labelled frames (%)", loc="left", fontsize=11, color=INK)
    for a in (ax, ax2):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(MUTED)
        a.grid(axis="y", color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=MUTED, labelsize=9)
    fig.suptitle(f"Sliding window ({variant}, 3 s, centred, every frame) on 6 validation groups × 3 seeds "
                 "(dot = mean, bar = ±1 SD over seeds)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{variant}_offset.png", dpi=150)
    print("saved", OUT_DIR / f"{variant}_offset.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "E")
