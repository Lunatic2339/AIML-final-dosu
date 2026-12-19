# [추가] 실패 분석 1 (12/17): 최종 방식 (E_win) 의 매 프레임 12동작 혼동 행렬 — 검증 + 테스트
#   새 학습·예측 없음. 이미 저장된 매 프레임 예측만 씀
#     검증 = results/sliding_val/E_win_seed<s>.csv (6묶음 × 시드 3개, 그 사람을 빼고 학습한 모델)
#     테스트 = results/test/E_win_frames.csv (최종 모델 3개, 1D3·self1216)
#   라벨 있고 예측 있는 프레임만. 모델 3개 (시드) 프레임을 합쳐서, 정답 동작(행)마다 어디로 예측했는지 % (행 합 = 100%)
#   쓰는 법 (채점기준 실패 분석 3번): 검증에서 헷갈린 쌍 = "새 사람에서는 여기서 틀릴 것" 이라는 예측
#     → 테스트에서 같은 쌍이 나오면 원래 약한 곳, 검증에 없던 쌍이면 그 영상(사람·환경) 때문일 가능성
# 실행: final_project 폴더에서  python scripts/check/confusion_frames_dosu.py
#       → results/failure/confusion_frames.png, confusion_frames.txt, confusion_frames.csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.stdout.reconfigure(errors="replace")   # 윈도우 기본 인코딩(cp949)으로 출력을 파일·파이프에 보내도 멈추지 않게
ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "results" / "failure"
SEEDS = [71903002, 20220584, 20030107]
MOVES = ["Leg", "Arm", "Neck", "Chest", "Side", "Back-belly", "Trunk", "Arm-leg 1",
         "Whole-body", "Jump", "Arm-leg 2", "Breathing"]
TICKS = [f"{i + 1:02d} {m}" for i, m in enumerate(MOVES)]
CMAP = LinearSegmentedColormap.from_list(            # confusion_dosu.py 와 같은 한 색(파랑)
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK_ON_DARK, MUTED = "#1f2328", "#ffffff", "#59636e"


def load_panels():
    """칸 이름 → 프레임 표 (move_true, move_pred), 예측 없는 라벨 프레임 수"""
    val = pd.concat([pd.read_csv(ROOT / "results" / "sliding_val" / f"E_win_seed{s}.csv", encoding="utf-8-sig")
                     for s in SEEDS], ignore_index=True)
    test = pd.read_csv(ROOT / "results" / "test" / "E_win_frames.csv", encoding="utf-8-sig")
    panels = {"Validation (6 people, leave-one-out)": val,
              "Test 1D3 (YouTube)": test[test["source"] == "dosu_1D3AEkrSjzQ"],
              "Test self1216 (self-recorded)": test[test["source"] == "dosu_self1216"]}
    out = {}
    for name, f in panels.items():
        lab = f[f["move_true"] >= 0]
        out[name] = (lab[lab["move_pred"] >= 0], int((lab["move_pred"] < 0).sum()))
    return out


def confusion(f):
    cm = np.zeros((12, 12), dtype=int)
    np.add.at(cm, (f["move_true"].values, f["move_pred"].values), 1)
    return cm


def top_pairs(cm, pct, k=8):
    off = [(pct[i, j], cm[i, j], i, j) for i in range(12) for j in range(12) if i != j and cm[i, j] > 0]
    return sorted(off, reverse=True)[:k]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = load_panels()
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    lines = ["실패 분석 1 — E_win 매 프레임 12동작 혼동 행렬 (라벨 있고 예측 있는 프레임, 모델 3개 합침, 행 = 정답 동작 100%)", ""]
    rows, pct_val = [], None
    for ax, (name, (f, n_no)) in zip(axes, panels.items()):
        cm = confusion(f)
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
        acc = np.trace(cm) / cm.sum() * 100
        if pct_val is None:
            pct_val = pct
        ax.imshow(pct, cmap=CMAP, vmin=0, vmax=100)
        for i in range(12):
            for j in range(12):
                if pct[i, j] >= 2:                           # 2% 이상만 숫자 (나머지는 색만)
                    ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                            color=INK_ON_DARK if pct[i, j] >= 55 else INK)
        ax.set_xticks(range(12), TICKS, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(12), TICKS, fontsize=8)
        ax.set_xlabel("predicted move", fontsize=9, color=MUTED)
        ax.set_ylabel("true move", fontsize=9, color=MUTED)
        ax.set_title(f"{name}\npooled frame acc {acc:.1f}%  (frames = {cm.sum():,})", fontsize=11, loc="left", color=INK)
        for side in ax.spines.values():
            side.set_visible(False)

        lines.append(f"[{name}] 합친 정확도 {acc:.1f}% (프레임 {cm.sum()}, 예측 없는 라벨 프레임 {n_no})")
        lines.append("  가장 많이 헷갈린 쌍 (정답 동작 프레임 중 그쪽으로 예측한 %)" + ("" if name.startswith("Val") else "  | 검증에서 같은 쌍"))
        for p_, c, i, j in top_pairs(cm, pct):
            extra = "" if name.startswith("Val") else f"  | {pct_val[i, j]:5.1f}%"
            lines.append(f"   {TICKS[i]:14s} → {TICKS[j]:14s} {p_:5.1f}%  ({c}/{cm[i].sum()}){extra}")
        lines.append("  동작별 정답률 (%): " + ", ".join(f"{i + 1} {pct[i, i]:.0f}" for i in range(12)))
        lines.append("")
        for i in range(12):
            for j in range(12):
                rows.append({"panel": name, "true": TICKS[i], "pred": TICKS[j], "frames": cm[i, j], "pct": round(pct[i, j], 2)})

    fig.suptitle("Where the final model (E_win) confuses moves: validation vs. the two unseen test videos "
                 "(every frame, 3 models pooled, row = 100%)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_frames.png", dpi=130)
    pd.DataFrame(rows).to_csv(OUT_DIR / "confusion_frames.csv", index=False, encoding="utf-8-sig")
    text = "\n".join(lines)
    (OUT_DIR / "confusion_frames.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
