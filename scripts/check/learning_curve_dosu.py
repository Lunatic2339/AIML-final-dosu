# [추가] 학습 곡선: (가) 돌아가며 검증의 epoch 마다 기록 (history.csv) 으로
# 30번 반복 동안 학습·검증 손실과 점수가 어떻게 변했는지 → 덜 배움 / 외움(과적합) / 못 배움 판단
#   6묶음 × 시드 3개 = 18번의 평균 (띠 = ± 표준편차), 최고 시점(검증 12동작 점수 최고) 분포
# 실행: final_project 폴더에서  python scripts/check/learning_curve_dosu.py [라벨 실험, 기본 E]
#       → results/val_cv/learning_curve_<V>.png, learning_curve_<V>.txt
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parent.parent.parent
CV_DIR = ROOT / "results" / "val_cv"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # 범주 색 1·2·3번 (고정 순서)
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"


def load(variant):
    hs, best = [], []
    for f in sorted(CV_DIR.glob(f"{variant}_seed*/val_*/history.csv")):
        hs.append(pd.read_csv(f))
        best.append(json.load(open(f.parent / "summary.json", encoding="utf-8"))["best_epoch"])
    return hs, best


def band(ax, ep, runs, col, color, label):
    v = np.stack([h[col].values for h in runs])
    if col.endswith("acc") or col.endswith("move"):
        v = v * 100
    m, s = v.mean(axis=0), v.std(axis=0)
    ax.fill_between(ep, m - s, m + s, color=color, alpha=0.15, linewidth=0)
    ax.plot(ep, m, color=color, linewidth=2, label=label)
    ax.text(ep[-1] + 0.6, m[-1], f"{label} {m[-1]:.1f}" if "acc" in col or "move" in col else f"{label} {m[-1]:.2f}",
            color=INK, fontsize=9, va="center")
    return m


def style(ax, n=None):
    if n:                                                # 눈금은 1~n 만 (오른쪽 여백은 선 이름 자리)
        ax.set_xticks([1] + list(range(5 if n <= 30 else 10, n + 1, 5 if n <= 30 else 10)))
        ax.spines["bottom"].set_bounds(1, n)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)


def main(variant):
    runs, best = load(variant)
    ep = runs[0]["epoch"].values
    n = len(ep)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1, 1, 0.6]})

    ax = axes[0]
    tl = band(ax, ep, runs, "train_loss", BLUE, "train")
    vl = band(ax, ep, runs, "val_loss", ORANGE, "val")
    ax.set_title("Loss (cross-entropy)", loc="left", fontsize=11)
    ax.set_xlabel("epoch"); ax.set_xlim(1, n * 1.2)
    style(ax, n); ax.legend(frameon=False, fontsize=9, loc="upper right")

    ax = axes[1]
    ta = band(ax, ep, runs, "train_acc", BLUE, "train (24 labels)")
    va = band(ax, ep, runs, "val_acc", ORANGE, "val (24 labels)")
    vm = band(ax, ep, runs, "val_acc_move", AQUA, "val (12 moves)")
    ax.set_title("Accuracy (%)", loc="left", fontsize=11)
    ax.set_xlabel("epoch"); ax.set_xlim(1, n * 1.4)
    style(ax, n); ax.legend(frameon=False, fontsize=9, loc="lower right")

    ax = axes[2]
    ax.hist(best, bins=np.arange(0.5, n + 1.5, 1 if n <= 30 else 2), color=BLUE, edgecolor="white", linewidth=2)
    ax.set_title("Best epoch (val 12-move acc)", loc="left", fontsize=11)
    ax.set_xlabel("epoch"); ax.set_ylabel("runs")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    style(ax)

    fig.suptitle(f"Learning curve, label {variant}, rotating validation (6 groups x 3 seeds = {len(runs)} runs, "
                 "line = mean, band = ±1 SD)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CV_DIR / f"learning_curve_{variant}.png", dpi=130)

    rows = []
    for e in [x for x in [1, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100] if x <= n]:
        i = e - 1
        rows.append({"epoch": e, "train_loss": round(tl[i], 3), "val_loss": round(vl[i], 3),
                     "train_acc": round(ta[i], 1), "val_acc": round(va[i], 1), "val_acc_move": round(vm[i], 1)})
    t = pd.DataFrame(rows)
    text = (f"라벨 {variant}, (가) {len(runs)}번 평균\n" + t.to_string(index=False) +
            f"\n\n최고 시점 (epoch): {sorted(best)}\n"
            f"검증 손실이 가장 낮은 epoch (평균 곡선): {int(ep[np.argmin(vl)])}\n"
            f"마지막 5번 ({n - 4}~{n}) 동안 변화: 학습 점수 {ta[-1] - ta[-6]:+.1f}, 검증 점수(24) {va[-1] - va[-6]:+.1f}, "
            f"검증 12동작 {vm[-1] - vm[-6]:+.1f}, 검증 손실 {vl[-1] - vl[-6]:+.3f}")
    (CV_DIR / f"learning_curve_{variant}.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "E")
