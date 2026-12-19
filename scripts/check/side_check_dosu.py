# [추가] D 라벨에서 ③⑤⑦⑨ 의 앞/뒤 반쪽을 못 맞히는 원인 확인
# 가설: 사람(영상)마다 시작하는 쪽(왼쪽/오른쪽)이 달라서, 같은 "앞 반쪽" 정답이 사람마다 다른 동작을 가리킨다
#   1. 사람마다 1번째 조각을 기준 사람(3bq 1번째)의 1번째·2번째 조각, 1번째 좌우반전과 비교 (cm, 90프레임 단위)
#      + (가) D 결과에서 그 사람을 검증으로 썼을 때 앞/뒤 반쪽을 맞힌 비율
#   2. ⑤⑦⑨ 조각마다 머리가 골반 기준 화면 어느 쪽으로 기우는지 (cm, 부호)
#   3. 영상 프레임으로 눈으로 확인: ⑤ 옆구리운동, ⑨ 온몸운동의 1번째·2번째 조각 가운데 장면
# 테스트 영상(1D3) 은 안 씀
# 실행: final_project 폴더에서  python scripts/check/side_check_dosu.py
#       → results/side_check/side_check.csv/.txt, head_side.csv/.txt, frames_5_9.jpg
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results" / "side_check"
OUT.mkdir(parents=True, exist_ok=True)
MOVES = {3: "Neck", 5: "Side", 7: "Trunk", 9: "Whole-body", 4: "Chest", 8: "Arm-leg 1", 11: "Arm-leg 2"}
PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
         (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR = np.arange(33)
for a, b in PAIRS:
    MIRROR[a], MIRROR[b] = b, a


def mirror(p):
    m = p[:, MIRROR].copy()
    m[..., 0] *= -1
    return m


def dist(a, b, joints):
    return np.linalg.norm(a[:, joints] - b[:, joints], axis=2).mean() * 100


def who(source):
    """dosu_qrDoX1XCsPs_L_wide → qrD-L"""
    s = source.replace("dosu_", "")
    side = "-L" if "_L_" in s else "-R" if "_R_" in s else ""
    return s[:3] + side


def distance_table():
    X = np.load(ROOT / "data" / "dataset" / "quarter_X_cv.npy").reshape(-1, 90, 33, 3)
    u = pd.read_csv(ROOT / "data" / "dataset" / "quarter_units_cv.csv", encoding="utf-8-sig")
    u["who"] = u["source"].map(who)
    P = pd.concat([pd.read_csv(f, encoding="utf-8-sig")
                   for f in (ROOT / "results" / "val_cv").glob("D_seed*/val_*/val_predictions.csv")])
    P["who"] = P["source"].map(who)
    P = P[P.move_true == P.move_pred]                       # 동작을 맞힌 조각만
    rows = []
    for m, name in MOVES.items():
        joints = list(range(11)) if m == 3 else list(range(33))   # ③ 은 머리만 (라벨 만들 때와 같음)
        g = u[u.label == m]
        inst = {}
        for i, r in g.iterrows():
            inst.setdefault((r.who, r.occurrence), {})[r.pos] = X[i]
        ref_key = sorted(inst)[0]
        R = inst[ref_key]
        for k in sorted(inst):
            q1 = inst[k][1]
            a, b, c = dist(q1, R[1], joints), dist(q1, R[2], joints), dist(q1, mirror(R[1]), joints)
            p = P[(P.label == m) & (P.who == k[0])]
            rows.append({"move": m, "name": name, "who": k[0], "occurrence": k[1],
                         "vs_ref_q1_cm": round(a, 1), "vs_ref_q2_cm": round(b, 1), "vs_ref_q1_mirror_cm": round(c, 1),
                         "starts": "same side" if a < c else "opposite side",
                         "half_acc_pct": round((p.y_true % 2 == p.y_pred % 2).mean() * 100)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "side_check.csv", index=False, encoding="utf-8-sig")
    text = (f"기준 = 각 동작에서 {ref_key[0]} {ref_key[1]}번째 영상의 1번째 조각\n"
            "starts = 1번째 조각이 기준 1번째(그대로)와 기준 1번째(좌우반전) 중 어느 쪽에 더 가까운가\n"
            "half_acc_pct = (가) D 에서 이 사람을 검증으로 썼을 때, 동작을 맞힌 조각 중 앞/뒤 반쪽까지 맞힌 %\n\n"
            + df.to_string(index=False))
    (OUT / "side_check.txt").write_text(text, encoding="utf-8")
    print(text)


def head_side():
    """⑤⑦⑨: 조각마다 머리(코) x - 골반 가운데 x 평균 (cm). 부호 = 몸이 화면 기준 어느 쪽으로 기우는지"""
    X = np.load(ROOT / "data" / "dataset" / "quarter_X_cv.npy").reshape(-1, 90, 33, 3)
    u = pd.read_csv(ROOT / "data" / "dataset" / "quarter_units_cv.csv", encoding="utf-8-sig")
    u["who"] = u["source"].map(who)
    rows = []
    for m in [5, 7, 9]:
        for (w, o), g in u[u.label == m].groupby(["who", "occurrence"]):
            row = {"move": m, "name": MOVES[m], "who": w, "occurrence": o}
            for p in [1, 2, 3, 4]:
                x = X[g[g.pos == p].index[0]]
                row[f"q{p}_head_x_cm"] = round(((x[:, 0, 0] - (x[:, 23, 0] + x[:, 24, 0]) / 2).mean()) * 100, 1)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "head_side.csv", index=False, encoding="utf-8-sig")
    text = "머리(코) x - 골반 가운데 x 평균 (cm), 부호 = 화면 기준 기우는 쪽\n\n" + df.to_string(index=False)
    (OUT / "head_side.txt").write_text(text, encoding="utf-8")
    print(text)


def frame_sheet():
    q = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    crops = pd.read_csv(ROOT / "data" / "dosu_crops.csv").set_index("name")
    people = ["dosu_xDwU9iR9fzg", "dosu_3bqXGMrfY4U", "dosu_z43K8r7Vyg8_mid_wide", "dosu_qrDoX1XCsPs_L_wide",
              "dosu_qrDoX1XCsPs_R_wide", "dosu_O8iBqcw0Veo", "dosu_9FJvLKJk2Sw"]
    cols = [(5, 1), (5, 2), (9, 1), (9, 2)]
    H = 260
    sheet = []
    for src in people:
        video = "dosu_" + src.replace("dosu_", "")[:11]
        cap = cv2.VideoCapture(str(ROOT / "data" / "raw_videos" / f"{video}.mp4"))
        cells = []
        for m, k in cols:
            r = q[(q.source == src) & (q.label == m) & (q.occurrence == 1) & (q.quarter == k)].iloc[0]
            cap.set(cv2.CAP_PROP_POS_MSEC, (r.start + r.end) / 2 * 1000)
            ok, img = cap.read()
            if src in crops.index:                         # 여러 명 나오는 영상은 이 사람 부분만
                w = img.shape[1]
                img = img[:, int(crops.loc[src, "x0"] * w):int(crops.loc[src, "x1"] * w)]
            img = cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H))
            img = cv2.copyMakeBorder(img, 28, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(img, f"{who(src)}  {MOVES[m]} q{k}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
            cells.append(img)
        cap.release()
        w = max(c.shape[1] for c in cells)
        cells = [cv2.copyMakeBorder(c, 0, 0, 0, w - c.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in cells]
        sheet.append(np.hstack(cells))
    W = max(s.shape[1] for s in sheet)
    sheet = [cv2.copyMakeBorder(s, 0, 0, 0, W - s.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for s in sheet]
    cv2.imwrite(str(OUT / "frames_5_9.jpg"), np.vstack(sheet))


if __name__ == "__main__":
    distance_table()
    head_side()
    frame_sheet()
