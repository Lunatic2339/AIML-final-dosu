# 보간 실험: 단위(4분의 1 / 2분의 1 / 동작 전체)를 N 프레임으로 늘이고 줄일 때 어떤 보간이 움직임을 가장 덜 잃나
# 방법: 단위의 원래 프레임들 → N 프레임으로 맞춤 → 같은 방법으로 원래 시각으로 다시 되돌림 → 원래 자세와의 차이 (cm)
#       (N 프레임에 움직임이 얼마나 남아 있는지를 재는 것. 차이가 작을수록 정보 손실이 적음)
# 보간 방법: 가까운 프레임 복사 / 선형 (앞뒤 2장) / 3차 곡선 (cubic spline)
# 데이터: 학습·검증 영상 6개 (사람 7명)의 후처리 F, 4분의 1 경계는 data/dosu_labels_quarters.csv. 테스트 1D3 는 안 씀
# 실행: final_project 폴더에서  python scripts/check/interp_exp_dosu.py   → results/interp_exp/interp_exp.txt, interp_exp.png
import os
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(errors="replace")   # 윈도우 기본 인코딩(cp949)으로 출력을 파일·파이프에 보내도 멈추지 않게

fp = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # final_project 폴더
os.chdir(fp)
OUT = "results/interp_exp"
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

PEOPLE = [("dosu_xDwU9iR9fzg", "dosu_xDwU9iR9fzg"), ("dosu_3bqXGMrfY4U", "dosu_3bqXGMrfY4U"),
          ("dosu_z43K8r7Vyg8_mid_wide", "dosu_z43K8r7Vyg8"), ("dosu_qrDoX1XCsPs_L_wide", "dosu_qrDoX1XCsPs"),
          ("dosu_qrDoX1XCsPs_R_wide", "dosu_qrDoX1XCsPs"), ("dosu_O8iBqcw0Veo", "dosu_O8iBqcw0Veo"),
          ("dosu_9FJvLKJk2Sw", "dosu_9FJvLKJk2Sw")]
METHODS = ["가까운 프레임", "선형", "3차 곡선"]
NS = [15, 30, 45, 60, 90]
UNIT_TYPES = {"4분의 1": [[1], [2], [3], [4]], "2분의 1": [[1, 2], [3, 4]], "동작 전체": [[1, 2, 3, 4]]}

quarters = pd.read_csv("data/dosu_labels_quarters.csv", encoding="utf-8-sig")
info = pd.read_csv("data/dosu_video_info.csv")


def interp(t_src, P_src, t_new, method):
    """t_src 시각의 자세 P_src (n,33,3) 로 t_new 시각의 자세를 만듦"""
    flat = P_src.reshape(len(P_src), -1)
    if method == "가까운 프레임":
        idx = np.abs(t_src[None, :] - t_new[:, None]).argmin(axis=1)
        out = flat[idx]
    elif method == "선형":
        out = np.stack([np.interp(t_new, t_src, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    else:
        out = CubicSpline(t_src, flat, axis=0)(t_new)
    return out.reshape(len(t_new), 33, 3)


rows = []
for name, video in PEOPLE:
    P = np.load(f"data/processed/{name}_F.npy")
    fps = float(info[info["name"] == video]["fps"].values[0])
    t = np.load(f"data/processed/{name}_frames.npy") / fps
    q = quarters[quarters["source"] == name]
    for (move, occ), g in q.groupby(["label", "occurrence"]):
        g = g.set_index("quarter")
        for utype, parts in UNIT_TYPES.items():
            for part in parts:
                start, end = g.loc[part[0], "start"], g.loc[part[-1], "end"]
                keep = (t >= start) & (t < end)
                ts, Ps = t[keep], P[keep]
                if len(ts) < 10:
                    continue
                for n in NS:
                    t_norm = np.linspace(ts[0], ts[-1], n)                 # 단위를 n 프레임으로 (같은 간격)
                    for m in METHODS:
                        small = interp(ts, Ps, t_norm, m)                   # 줄이거나 늘림
                        back = interp(t_norm, small, ts, m)                 # 원래 시각으로 되돌림
                        err = np.linalg.norm(back - Ps, axis=2).mean() * 100
                        rows.append({"unit": utype, "N": n, "method": m, "err_cm": err, "len_s": end - start,
                                     "frames": len(ts)})

R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/interp_exp_rows.csv", index=False, encoding="utf-8-sig")
tab = R.pivot_table(index=["unit", "N"], columns="method", values="err_cm", aggfunc="mean")[METHODS]
lens = R.groupby("unit")[["len_s", "frames"]].mean()
lines = ["보간 실험 — 단위를 N 프레임으로 맞췄다가 원래 시각으로 되돌렸을 때 원래 자세와의 평균 관절 차이 (cm)",
         "단위 평균 길이: " + ", ".join(f"{u} {lens.loc[u, 'len_s']:.1f}초 ({lens.loc[u, 'frames']:.0f}프레임)" for u in UNIT_TYPES),
         tab.round(2).to_string()]
text = "\n".join(lines)
print(text)
open(f"{OUT}/interp_exp.txt", "w", encoding="utf-8").write(text)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, u in zip(axes, UNIT_TYPES):
    for m, c in zip(METHODS, ["#999999", "#FB8C00", "#006CB8"]):
        ax.plot(NS, tab.loc[u][m].values, "o-", color=c, label=m)
    ax.set_title(f"{u} (평균 {lens.loc[u, 'len_s']:.1f}초)", fontsize=10)
    ax.set_xlabel("맞춘 프레임 수 N", fontsize=9)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("되돌렸을 때 관절 차이 (cm)", fontsize=9)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/interp_exp.png", dpi=150)
