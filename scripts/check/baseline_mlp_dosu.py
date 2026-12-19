# [추가] 12/19 베이스라인 비교 (가이드 "제공된 베이스라인 MLP 와 최종 모델을 비교")
# 베이스라인 = 교수님 코드 그대로 + 우리 영상에서 돌리는 데 꼭 필요한 것만 바꿈 (사용자와 정함)
#   그대로: 입력 = 원본 키포인트 (후처리 없음, p1_2 가 저장한 _raw.npy = 교수님 p2 의 load_raw_keypoints 결과와 같음)
#           창 = 검출된 프레임 30개 (프레임 수 기준), 학습 창은 15프레임씩 (교수님 p2 create_sequences)
#           모델 = 교수님 MLP (Flatten 30·99 = 2,970 → 128 → 64 → 정답 수), Adam 0.001, 배치 16, 30 epoch,
#                  검증 정확도가 가장 높은 epoch (교수님 p3)
#   꼭 바꾼 것: 라벨 = 창 가운데 프레임의 동작 12개 (영상 하나 = 라벨 하나가 불가능, 세부 라벨 없음)
#               검증 = 최종 (E_win) 과 같은 6묶음 × 시드 3개
#               예측·채점 = 매 프레임 그 프레임을 가운데로 한 30프레임 창 → 프레임별 12동작 정답률 (sliding_val 과 같은 채점)
#   비교는 검증 6묶음에서만 (테스트 영상은 안 씀)
# 실행: final_project 폴더에서  python scripts/check/baseline_mlp_dosu.py   (먼저 p1_2, p2)
#       → results/baseline/baseline_seed<s>.csv (프레임별 예측), history.csv, per_person.csv, summary.txt
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "check"))
from p2_create_dataset_dosu import PEOPLE, MOVES
from p3_train_mlp_dosu import ActionMLP, SEEDS, N_MOVES, BATCH_SIZE, EPOCHS, LEARNING_RATE
from sliding_val_dosu import frame_truth, frame_scores, pm

sys.stdout.reconfigure(errors="replace")
PROC = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "baseline"
SEQ_LENGTH, STRIDE = 30, 15          # 교수님 p2 / p4 값 그대로
CHUNK = 4000


def load_person(name, video, info):
    """원본 키포인트 (T, 33, 3), 검출된 프레임 번호, fps, 영상 전체 프레임 수"""
    row = info[info["name"] == video].iloc[0]
    return np.load(PROC / f"{name}_raw.npy"), np.load(PROC / f"{name}_frames.npy"), float(row["fps"]), int(row["total_frames"])


def train_windows(motion, frames, fps, quarters, name):
    """교수님 create_sequences: 검출 프레임 30개씩 15씩 밀기. 라벨 = 창 가운데 (16번째) 프레임의 동작, 없으면 뺌"""
    starts = np.arange(0, len(motion) - SEQ_LENGTH + 1, STRIDE)
    centre = frames[starts + SEQ_LENGTH // 2] / fps
    y = frame_truth(quarters, name, centre)
    keep = y >= 0
    X = np.stack([motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99) for s in starts[keep]]).astype(np.float32)
    return X, y[keep]


def predict_every_frame(model, motion, frames, total):
    """매 프레임: 그 프레임이 16번째가 되는 검출 프레임 30개 창 → 동작. 창을 못 만들면 -1"""
    pred = np.full(total, -1)
    row_of = np.full(total, -1)
    row_of[frames] = np.arange(len(frames))
    ok = np.where((row_of >= SEQ_LENGTH // 2) & (row_of + SEQ_LENGTH // 2 <= len(motion)))[0]
    model.eval()
    for part in np.array_split(ok, max(1, int(np.ceil(len(ok) / CHUNK)))):
        r = row_of[part]
        X = np.stack([motion[i - SEQ_LENGTH // 2:i + SEQ_LENGTH // 2].reshape(SEQ_LENGTH, 99) for i in r]).astype(np.float32)
        with torch.no_grad():
            pred[part] = model(torch.from_numpy(X)).argmax(dim=1).numpy()
    return pred


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    quarters = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    info = pd.read_csv(ROOT / "data" / "dosu_video_info.csv")
    groups = json.load(open(ROOT / "data" / "dataset" / "groups.json", encoding="utf-8"))["cv"]
    people = [(n, v, g) for n, v, g, split in PEOPLE if split == "cv"]

    data = {}
    for name, video, group in people:
        motion, frames, fps, total = load_person(name, video, info)
        X, y = train_windows(motion, frames, fps, quarters, name)
        data[name] = dict(motion=motion, frames=frames, fps=fps, total=total, X=X, y=y, group=group)
        print(f"{name:28s}: 학습 창 {len(y):4d}개 (30프레임, 15씩)")
    print(f"창 전체 {sum(len(d['y']) for d in data.values())}개, 모양 (N, {SEQ_LENGTH}, 99), 정답 {N_MOVES}개")

    history, frames_out = [], {s: [] for s in SEEDS}
    for seed in SEEDS:
        for g in groups:
            torch.manual_seed(seed)
            tr = [d for d in data.values() if d["group"] != g]
            va = [d for d in data.values() if d["group"] == g]
            Xtr, ytr = np.concatenate([d["X"] for d in tr]), np.concatenate([d["y"] for d in tr])
            Xva, yva = np.concatenate([d["X"] for d in va]), np.concatenate([d["y"] for d in va])
            loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr).long()),
                                batch_size=BATCH_SIZE, shuffle=True)
            model = ActionMLP(input_size=SEQ_LENGTH * 99, num_classes=N_MOVES)
            opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            loss_fn = nn.CrossEntropyLoss()
            best, best_state, best_ep = -1.0, None, 0
            for ep in range(EPOCHS):
                model.train()
                correct = 0
                for xb, yb in loader:
                    opt.zero_grad()
                    out = model(xb)
                    loss = loss_fn(out, yb)
                    loss.backward()
                    opt.step()
                    correct += (out.argmax(1) == yb).sum().item()
                model.eval()
                with torch.no_grad():
                    va_acc = (model(torch.from_numpy(Xva)).argmax(1).numpy() == yva).mean()
                history.append([seed, g, ep + 1, correct / len(ytr), va_acc])
                if va_acc > best:                       # 교수님 p3: 검증 정확도가 가장 높은 epoch
                    best, best_ep = va_acc, ep + 1
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_state)
            for d in va:
                name = [n for n, dd in data.items() if dd is d][0]
                times = np.arange(d["total"]) / d["fps"]
                pred = predict_every_frame(model, d["motion"], d["frames"], d["total"])
                frames_out[seed].append(pd.DataFrame({"source": name, "group": g, "frame": np.arange(d["total"]),
                                                      "time": times.round(3),
                                                      "move_true": frame_truth(quarters, name, times),
                                                      "move_pred": pred}))
            print(f"seed {seed} 검증 {g[:3]}: 학습 창 {len(ytr)}개, 최고 epoch {best_ep}, 검증 창 정확도 {best * 100:.1f}%")

    pd.DataFrame(history, columns=["seed", "group", "epoch", "train_acc", "val_acc"]).to_csv(OUT_DIR / "history.csv", index=False)
    rows = []
    for s in SEEDS:
        f = pd.concat(frames_out[s], ignore_index=True)
        f.to_csv(OUT_DIR / f"baseline_seed{s}.csv", index=False, encoding="utf-8-sig")
        win = {r["group"]: r["frame_acc"] for r in frame_scores(pd.read_csv(ROOT / "results" / "sliding_val" / f"E_win_seed{s}.csv",
                                                                            encoding="utf-8-sig"))}
        for r in frame_scores(f):
            rows.append({"seed": s, "person": r["group"][:3], "n_label_frames": r["n_label_frames"],
                         "n_no_pred": r["n_no_pred"], "base": r["frame_acc"], "e_win": win[r["group"]]})
    df = pd.DataFrame(rows)
    per_seed = df.groupby("seed")[["base", "e_win"]].mean()
    per_seed["gain"] = per_seed["e_win"] - per_seed["base"]
    per_person = df.groupby("person", sort=False).agg(base=("base", pm), e_win=("e_win", pm),
                                                      n_label_frames=("n_label_frames", "first"),
                                                      n_no_pred=("n_no_pred", "first"))
    per_person.columns = ["베이스라인 (교수님 방식)", "최종 E_win", "라벨 프레임 수", "베이스라인 예측 없음"]
    per_person.to_csv(OUT_DIR / "per_person.csv", encoding="utf-8-sig")
    lines = ["베이스라인 vs 최종 (검증 6묶음 × 시드 3개, 매 프레임 12동작 정답률, 테스트 영상 안 씀)", "",
             "베이스라인 = 교수님 코드 그대로 (원본 키포인트, 검출 프레임 30개 창, 학습 창 15씩, MLP 2,970→128→64→12,",
             "             Adam 0.001, 배치 16, 30 epoch, 검증 최고 epoch) + 라벨 = 창 가운데 동작, 예측 = 매 프레임 가운데 30프레임 창",
             "", "표 1. 전체 (6묶음 평균 → 시드 3개 평균 ± 편차, %)",
             f"  베이스라인          : {pm(per_seed['base'])}",
             f"  최종 E_win         : {pm(per_seed['e_win'])}",
             f"  나아진 만큼 (E_win − 베이스라인) : {per_seed['gain'].mean() * 100:+.1f} ± {per_seed['gain'].std(ddof=1) * 100:.1f}",
             "", "표 2. 사람(검증 묶음)별 (시드 3개 평균 ± 편차, %)", per_person.to_string(), ""]
    (OUT_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
