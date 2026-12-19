# [추가] (가) 돌아가며 검증의 12동작 혼동 행렬 (A~D)
# 입력: results/val_cv/<V>_seed<s>/val_<묶음>/val_predictions.csv  (p3_train_mlp_dosu.py cv, 최고 시점 예측)
# 6묶음 × 시드 3개 예측을 모두 합쳐서, 정답 동작(행)마다 어디로 예측했는지 % (행 합 = 100%)
# 실행: final_project 폴더에서  python scripts/check/confusion_dosu.py
#       → results/val_cv/confusion_12moves.png, confusion_top_pairs.txt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent.parent
CV_DIR = ROOT / "results" / "val_cv"
VARIANTS = {"A": "A  whole move (12)", "B": "B  half = set (24)", "C": "C  quarter (48)", "D": "D  front/back half (24)"}
SEEDS = [71903002, 20220584, 20030107]
MOVES = ["Leg", "Arm", "Neck", "Chest", "Side", "Back-belly", "Trunk", "Arm-leg 1",
         "Whole-body", "Jump", "Arm-leg 2", "Breathing"]
TICKS = [f"{i + 1:02d} {m}" for i, m in enumerate(MOVES)]
# 한 색(파랑) 밝음 → 어두움 (값이 클수록 진함)
CMAP = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK_ON_DARK = "#1f2328", "#ffffff"


def confusion(variant):
    """6묶음 × 시드 3개를 합친 12동작 혼동 행렬 (개수), 정확도"""
    cm = np.zeros((12, 12), dtype=int)
    for s in SEEDS:
        for f in (CV_DIR / f"{variant}_seed{s}").glob("val_*/val_predictions.csv"):
            p = pd.read_csv(f, encoding="utf-8-sig")
            np.add.at(cm, (p["move_true"].values, p["move_pred"].values), 1)
    return cm


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15, 14))
    lines = []
    for ax, (v, title) in zip(axes.ravel(), VARIANTS.items()):
        cm = confusion(v)
        pct = cm / cm.sum(axis=1, keepdims=True) * 100
        acc = np.trace(cm) / cm.sum() * 100
        ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
        for i in range(12):
            for j in range(12):
                if pct[i, j] >= 2:                           # 2% 이상만 숫자 (나머지는 색만)
                    ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color=INK_ON_DARK if pct[i, j] >= 55 else INK)
        ax.set_xticks(range(12), TICKS, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(12), TICKS, fontsize=8)
        ax.set_xlabel("predicted move", fontsize=9)
        ax.set_ylabel("true move", fontsize=9)
        ax.set_title(f"{title}  |  pooled acc {acc:.1f}%  (n = {cm.sum()})", fontsize=11, loc="left")
        for side in ax.spines.values():
            side.set_visible(False)

        # 가장 많이 헷갈린 쌍 (정답 동작 중 몇 %를 그쪽으로 예측했나)
        off = [(pct[i, j], cm[i, j], i, j) for i in range(12) for j in range(12) if i != j and cm[i, j] > 0]
        off.sort(reverse=True)
        lines.append(f"{title} | 합친 정확도 {acc:.1f}% (n = {cm.sum()})")
        for p_, c, i, j in off[:6]:
            lines.append(f"   {TICKS[i]:14s} → {TICKS[j]:14s} {p_:5.1f}%  ({c}/{cm[i].sum()})")
        lines.append("")

    fig.suptitle("12-move confusion matrix, rotating validation (6 groups x 3 seeds pooled), row = 100%",
                 fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(CV_DIR / "confusion_12moves.png", dpi=130)
    text = "\n".join(lines)
    print(text)
    (CV_DIR / "confusion_top_pairs.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
