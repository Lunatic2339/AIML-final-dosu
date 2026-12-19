# 동작 구간을 4분의 1 단위 4개로 나누기 — 사람이 찍은 동작 라벨(dosu_labels.csv)은 그대로 두고 새 파일을 만듦
#
# 관찰 (키포인트로 확인):
#   - 한 동작 = 한 세트를 두 번 (뒤 세트는 앞 세트와 거의 같음)
#   - 한 세트 = 반쪽 둘 (⑤ 옆구리·⑨ 온몸·⑦ 몸통은 뒤 반쪽이 좌우반전, ③ 목은 같음, 나머지는 서로 다른 움직임)
#     → 한 동작 = 4분의 1 단위 4개 (구간 약 12초면 하나에 약 3초, ⑩ 뜀뛰기는 약 2.5초, ⑫ 숨쉬기는 약 4초)
#   - 4분의 1 이 끝날 때마다 몸이 그 동작의 "시작 자세"로 돌아옴 → 이 순간을 경계로 씀
# 경계 정하는 법 (영상(사람)마다, 구간마다 그 영상의 키포인트로):
#   1) 세트 경계 (2|3번째 사이): 구간 가운데(명목) 주변 ±20% 안에서 33관절 전체가 시작 자세와 가장 가까운 순간
#      (③ 목운동은 머리만 움직여서 머리 관절 11개로만 거리)
#      시작 자세 = 1차: 구간 첫 0.2초 평균 → 2차: 1차로 찾은 4분의 1 시작 순간 4곳의 평균 (라벨 시작이 조금 어긋나도 괜찮게)
#   2) 반쪽 경계 (1|2, 3|4 사이): 두 세트는 같은 동작이므로 "세트 안 같은 상대 위치 h" 에서 나눔 →
#      h 를 0.4~0.6 사이에서 두 세트의 시작 자세 거리 합이 가장 작은 값으로 (한 세트에서만 우연히 생긴 골짜기를 피함)
#   3) 평평한 곳(⑩ 제자리 뛰기 등)이나 골짜기가 여러 개인 동작(② 팔운동)에서 아무 데나 고르지 않게,
#      명목 경계에서 멀어질수록 벌점 (1초에 5cm)
#   기준을 고른 근거: 4등분에서 ±30% 까지 허용하면 ②③⑫ 에서 1.5초 / 4.8초처럼 한쪽으로 쏠린 4분의 1 이 33개 생김,
#   ±20% + 두 세트 함께 고르기 → 1개 (경계에서 시작 자세와의 거리 중간값 4.6 → 5.2cm 로 거의 같음)
# 확인용: 4분의 1 마다 첫 번째(Q1)와 같은지(S) / 좌우반전인지(M) / 다른 움직임인지(D) 를 같이 저장
#
# 실행: final_project 폴더에서  python scripts/label_quarters_dosu.py
#       → data/dosu_labels_quarters.csv, results/label_quarters/ (영상별 그림, 구간별 확인표, 요약)
import os
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fp = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # final_project 폴더
os.chdir(fp)
OUT = "results/label_quarters"
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

FPS = 30            # 경계 계산은 30fps 로 맞춰서
N_Q = 4             # 동작 하나 = 4분의 1 단위 4개
SEARCH = 0.2        # 세트 경계: 명목 경계 주변 ±20% (4분의 1 길이 기준), 반쪽 경계: 세트 안 상대 위치 0.4~0.6
PENALTY = 0.05      # 명목 경계에서 1초 멀어질 때마다 5cm 벌점
SAME_CM = 12        # Q1 과 평균 관절 거리가 12cm 이하면 같은 움직임 (같은 위치끼리 중간값 약 8cm, 다른 움직임 약 20cm)
SMOOTH = 1.2        # 가우시안 스무딩 (프레임, 약 0.04초 — 과제3 후처리와 같은 정도)

# 사람 (키포인트 파일, 라벨 영상 id, 영상 이름) — 여러 명이 나오는 영상은 넉넉하게 자른 키포인트
PEOPLE = [("dosu_xDwU9iR9fzg", "xDwU9iR9fzg", "dosu_xDwU9iR9fzg"),
          ("dosu_3bqXGMrfY4U", "3bqXGMrfY4U", "dosu_3bqXGMrfY4U"),
          ("dosu_z43K8r7Vyg8_mid_wide", "z43K8r7Vyg8", "dosu_z43K8r7Vyg8"),
          ("dosu_qrDoX1XCsPs_L_wide", "qrDoX1XCsPs", "dosu_qrDoX1XCsPs"),
          ("dosu_qrDoX1XCsPs_R_wide", "qrDoX1XCsPs", "dosu_qrDoX1XCsPs"),
          ("dosu_O8iBqcw0Veo", "O8iBqcw0Veo", "dosu_O8iBqcw0Veo"),
          ("dosu_1D3AEkrSjzQ", "1D3AEkrSjzQ", "dosu_1D3AEkrSjzQ"),
          ("dosu_9FJvLKJk2Sw", "9FJvLKJk2Sw", "dosu_9FJvLKJk2Sw"),
          ("dosu_self1216", "self1216", "dosu_self1216")]          # [추가] 직접 찍은 영상 (데모·두 번째 테스트)

# 좌우 뒤집기: MediaPipe 왼쪽·오른쪽 관절 번호 바꾸고 x 부호 반대
PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
         (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR = np.arange(33)
for a, b in PAIRS:
    MIRROR[a], MIRROR[b] = b, a

ALL = list(range(33))
HEAD = list(range(11))       # ③ 목운동은 머리만 움직임 (몸은 허리에 손 짚고 그대로) → 머리 관절로만 거리

labels = pd.read_csv("data/dosu_labels.csv", encoding="utf-8-sig")
labels = labels[labels["label"].notna()]
info = pd.read_csv("data/dosu_video_info.csv")


def load_keypoints(name, video):
    """npz (행마다 [프레임, 관절, x, y, z, visibility]) → 시각(초), 자세 (프레임, 33, 3)"""
    d = np.load(f"data/raw_keypoints/{name}.npz")["data"]
    fps = float(info[info["name"] == video]["fps"].values[0])
    frames = np.unique(d[:, 0]).astype(int)
    row = {f: i for i, f in enumerate(frames)}
    pose = np.full((len(frames), 33, 3), np.nan)
    for r in d:
        pose[row[int(r[0])], int(r[1])] = r[2:5]
    return frames / fps, pose


def resample(t, pose, start, end):
    """구간을 30fps 로 (관절 좌표마다 선형 보간) + 약한 가우시안 스무딩"""
    g = np.arange(start, end, 1 / FPS)
    out = np.zeros((len(g), 33, 3))
    for j in range(33):
        for c in range(3):
            out[:, j, c] = np.interp(g, t, pose[:, j, c])
    return g, gaussian_filter1d(out, SMOOTH, axis=0)


def mirror(pose):
    m = pose[:, MIRROR].copy()
    m[..., 0] *= -1
    return m


def part_distance(a, b):
    """두 4분의 1 의 평균 관절 거리 (길이가 다르면 짧은 쪽에 맞춰 시간을 늘이고 줄임)"""
    n = min(len(a), len(b))
    ia = np.linspace(0, len(a) - 1, n).astype(int)
    ib = np.linspace(0, len(b) - 1, n).astype(int)
    return np.linalg.norm(a[ia] - b[ib], axis=2).mean()


def pose_distance(P, ref, joints):
    return np.linalg.norm(P[:, joints] - ref[joints], axis=2).mean(axis=1)


def find_cuts(dist, n):
    """시작 자세와의 거리(프레임마다)로 경계 3개를 고름 → [0, 경계1, 경계2, 경계3, n] (프레임 번호)"""
    q = n / N_Q
    # 1) 세트 경계 (가운데)
    idx = np.arange(int(2 * q - SEARCH * q), int(2 * q + SEARCH * q))
    mid = int(idx[np.argmin(dist[idx] + PENALTY * np.abs(idx - 2 * q) / FPS)])
    # 2) 반쪽 경계: 두 세트에서 같은 상대 위치 h
    best_h, best_cost = 0.5, None
    for h in np.arange(0.5 - SEARCH / 2, 0.5 + SEARCH / 2 + 1e-9, 0.005):
        a, b = int(h * mid), mid + int(h * (n - mid))
        cost = dist[a] + dist[b] + PENALTY * abs(h - 0.5) * n / FPS
        if best_cost is None or cost < best_cost:
            best_h, best_cost = h, cost
    return [0, int(best_h * mid), mid, mid + int(best_h * (n - mid)), n]


rows = []
seg_rows = []      # 구간마다 확인용: 4분의 1 길이, 같은 위치끼리 거리 (Q1↔Q3, Q2↔Q4)
curves = {}
for name, vid_id, video in PEOPLE:
    t, pose = load_keypoints(name, video)
    segs = labels[labels["id"] == vid_id].sort_values("start")
    occurrence = {}
    for _, s in segs.iterrows():
        move = int(s["label"])
        occurrence[move] = occurrence.get(move, 0) + 1
        keep = (t >= s["start"] - 0.5) & (t < s["end"] + 0.5)
        g, P = resample(t[keep], pose[keep], s["start"], s["end"])
        n = len(P)
        joints = HEAD if move == 3 else ALL
        # 1차: 구간 첫 0.2초를 시작 자세로
        ref = P[:6].mean(axis=0)
        cuts = find_cuts(pose_distance(P, ref, joints), n)
        # 2차: 1차로 찾은 4분의 1 시작 순간(각 0.2초) 4곳의 평균 자세를 시작 자세로 다시
        #      (라벨 시작 순간이 앞 동작의 끝 자세에 걸쳐 있어도 나머지 세 경계가 바로잡음)
        ref = np.mean([P[c:c + 6].mean(axis=0) for c in cuts[:N_Q]], axis=0)
        dist = pose_distance(P, ref, joints)
        cuts = find_cuts(dist, n)
        parts = [P[cuts[i]:cuts[i + 1]] for i in range(N_Q)]
        # 두 세트가 같은 동작이므로 경계가 맞으면 Q1≈Q3, Q2≈Q4
        seg_rows.append({"source": name, "label": move, "occurrence": occurrence[move], "seg_start": s["start"], "seg_end": s["end"],
                         "quarter_lens": "/".join(f"{(cuts[i + 1] - cuts[i]) / FPS:.1f}" for i in range(N_Q)),
                         "q1_q3_cm": round(part_distance(parts[0], parts[2]) * 100, 1),
                         "q2_q4_cm": round(part_distance(parts[1], parts[3]) * 100, 1),
                         "boundary_dist_cm": "/".join(f"{dist[c] * 100:.1f}" for c in cuts[1:-1])})
        for k in range(N_Q):
            same = part_distance(parts[0], parts[k])
            mirr = part_distance(mirror(parts[0]), parts[k])
            if k == 0:
                rel = "-"
            elif same * 100 <= SAME_CM:
                rel = "S"
            elif mirr < 0.7 * same:          # 좌우를 뒤집었을 때 확실히 더 가까우면 좌우반전
                rel = "M"
            else:
                rel = "D"
            rows.append({"source": name, "id": vid_id, "label": move, "name": s["name"], "occurrence": occurrence[move],
                         "quarter": k + 1, "start": round(g[cuts[k]], 2), "end": round(g[cuts[k + 1] - 1] + 1 / FPS, 2),
                         "rel_to_q1": rel, "dist_same_cm": round(same * 100, 1), "dist_mirror_cm": round(mirr * 100, 1),
                         "start_pose_dist_cm": round(dist[cuts[k]] * 100, 1)})
        curves[(name, move, occurrence[move])] = (g - s["start"], dist, [g[c] - s["start"] for c in cuts[1:-1]], s["end"] - s["start"])

quarters = pd.DataFrame(rows)
quarters.to_csv("data/dosu_labels_quarters.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 요약
quarters["len"] = quarters["end"] - quarters["start"]
lines = [f"4분의 1 단위 {len(quarters)}개 (구간 {len(quarters) // N_Q}개 × {N_Q}), 사람 {quarters['source'].nunique()}명",
         f"길이: 중간값 {quarters['len'].median():.2f}초, 10~90% {quarters['len'].quantile(0.1):.2f}~{quarters['len'].quantile(0.9):.2f}초, "
         f"최소 {quarters['len'].min():.2f} 최대 {quarters['len'].max():.2f}",
         "경계에서 시작 자세와의 거리 (cm, Q2~Q4 시작): 동작별 중간값"]
b = quarters[quarters["quarter"] > 1]
for move, g in b.groupby("label"):
    rel = g.groupby("quarter")["rel_to_q1"].agg(lambda x: "".join(x))
    lines.append(f"  {move:2d} {g['name'].iloc[0]:8s} 경계 거리 {g['start_pose_dist_cm'].median():5.1f}cm | 길이 {g['len'].median():.2f}초"
                 f" | Q1 대비 (Q2/Q3/Q4): {rel.get(2, '')} / {rel.get(3, '')} / {rel.get(4, '')}")
segs_df = pd.DataFrame(seg_rows)
segs_df.to_csv(f"{OUT}/segments.csv", index=False, encoding="utf-8-sig")
lines.append("영상(사람)마다: 경계에서 시작 자세와의 거리 중간값 / 같은 위치끼리 거리 중간값 (Q1↔Q3, Q2↔Q4)")
for src_name, g in b.groupby("source"):
    sg = segs_df[segs_df["source"] == src_name]
    lines.append(f"  {src_name:28s} 경계 {g['start_pose_dist_cm'].median():4.1f}cm | Q1↔Q3 {sg['q1_q3_cm'].median():4.1f}cm, "
                 f"Q2↔Q4 {sg['q2_q4_cm'].median():4.1f}cm | 길이 {g['len'].median():.2f}초")
text = "\n".join(lines)
print(text)
open(f"{OUT}/summary.txt", "w", encoding="utf-8").write(text)

# ---------------------------------------------------------------- 그림: 영상(사람)마다 구간 전부, 시작 자세와의 거리 + 고른 경계
for name, _, _ in PEOPLE:
    keys = sorted([k for k in curves if k[0] == name], key=lambda k: (k[2], k[1]))
    cols = 6
    rows_n = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(18, 2.4 * rows_n), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, key in enumerate(keys):
        ax = axes[i // cols, i % cols]
        ax.axis("on")
        x, d, cut, length = curves[key]
        ax.plot(x, d * 100, color="#006CB8", lw=1.2)
        for k in range(1, N_Q):
            ax.axvline(k * length / N_Q, color="#999", ls=":", lw=0.8)
        for c in cut:
            ax.axvline(c, color="#C00000", lw=1.2)
        ax.set_title(f"{'①②③④⑤⑥⑦⑧⑨⑩⑪⑫'[key[1] - 1]} #{key[2]} ({length:.1f}s)", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"{name}: distance to the move's start pose (cm) — red = chosen quarter boundary, dotted = equal quarters", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/curves_{name}.png", dpi=90)
    plt.close(fig)
print(f"→ data/dosu_labels_quarters.csv, {OUT}/")
