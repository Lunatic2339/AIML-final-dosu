
# [추가] 교수님 p3 복사본 (국군도수체조). 바꾼 곳은 [추가] / [수정] 표시
# 12/12 사용자와 하나씩 정한 학습 방식
#   1. 검증 (테스트 1D3 는 여기서 안 씀)
#      (나) fixed: 1묶음 고정 = 시드 71903002 로 6묶음 중 무작위 1묶음 (→ 3bq), 나머지 5묶음으로 학습
#      (가) cv   : 6묶음을 한 번씩 검증으로, 나머지 5묶음으로 학습 → 6번 (다른 건 (나)와 전부 같음)
#                  (나) 결과 "12동작 검증 점수가 A~D 모두 97~100% 로 천장" → 가설 "3bq 가 쉬운 사람이라서"
#   2. 모델: 교수님 MLP 그대로 (Flatten → 128 → 64 → 정답 개수), 입력 = 90프레임 × 99
#   3. 학습 설정: 교수님 값 그대로 (30 epoch, lr 0.001, 배치 16, Adam, CrossEntropy)
#      E 학습 곡선 (scripts/check/learning_curve_dosu.py): 과적합 없음, 검증 12동작이 마지막 5번 동안 +1.2 로 조금 오름
#      → 반복 횟수만 바꿔 보는 실험: 4번째 인자로 epoch (예: 60) → 결과 폴더 이름에 _ep60
#   4. 최종 모델: 교수님 방식 = 검증 점수가 가장 높았던 epoch 저장
#      검증 점수 = 12동작으로 합친 정확도 (모델이 고른 세부 라벨 → 그 라벨이 속한 동작)
#   5. 시드 3개: 71903002, 20220584, 20030107
# 라벨 실험 A~D (p2 의 단위 + 세부 라벨)
#   A = 동작 전체, 12개    B = 2분의 1(세트), 24개    C = 4분의 1, 48개    D = 4분의 1 → 앞·뒤 반쪽, 24개
#   → (가) 결과로 D 선택. D 에서 ⑤⑦⑨ 의 앞/뒤 반쪽 점수가 43~53% (scripts/check/side_check_dosu.py)
#     원인: qrD 두 사람이 ⑤⑦⑨ 를 반대쪽부터 함 (거울처럼 시연), O8i 도 ⑨ 한 번 반대 → "앞 반쪽" 이 사람마다 다른 쪽
#   E = D 와 같고 ⑤⑦⑨ 만 "앞/뒤 반쪽" 대신 실제로 기운 방향 (머리가 골반보다 화면 − 쪽 = 0, + 쪽 = 1), 24개
#   E_win (12/16) = E 와 라벨 규칙·모델·학습 설정 모두 같고, 학습·검증 샘플만 "어긋난 창" (p2_create_window_dataset_dosu.py)
#       = 0.25초마다 3초 가운데 창 (p4 예측과 같은 창), 라벨은 창 가운데 프레임 기준, 동작 경계에 걸친 창 포함
#       검증 점수 (최고 epoch 고르기) = 빠진 사람의 같은 창으로 잰 12동작 정확도 (매 프레임 채점을 0.25초마다 뽑아 본 값)
#       (E 의 조각 단위 검증으로 고르면 "경계를 맞췄을 때 좋은 epoch" 가 뽑혀서 실시간 예측과 안 맞음)
# 실행: final_project 폴더에서  python scripts/p3_train_mlp_dosu.py <fixed|cv|final> [A~E|E_win|all] [시드|all] [epoch]
#       (안 주면 A~E 전부, 30. all 도 A~E 만 = 예전과 같음. E_win 은 이름으로 따로)
#       final (12/16 최종 모델) = 검증 사람 없이 6묶음 (7명) 전부로 학습, 반복 30번 고정, 마지막 epoch 저장
#             (검증이 없어서 최고 epoch 를 못 고름. E_win cv 평균 검증 곡선이 24번 이후 79~81% 로 평평 → 교수님 값 30 그대로)
#             python scripts/p3_train_mlp_dosu.py final E_win → checkpoints/final/E_win_seed<s>.pth, results/final/E_win_seed<s>/
#             시드 3개 모델 → 테스트는 각각 채점해서 평균 ± 편차, 데모는 첫 시드 (71903002) 모델 하나 (p4_predict_dosu.py)
#       fixed → checkpoints/val_fixed/<V>_seed<s>.pth, results/val_fixed/<V>_seed<s>/
#       cv    → checkpoints/val_cv/<V>_seed<s>/val_<묶음>.pth, results/val_cv/<V>_seed<s>/val_<묶음>/
#               (처음엔 모델을 저장 안 했음. 12/16 실시간 예측을 검증 6묶음에서 확인하려고 저장 추가.
#                시드가 같으면 학습이 똑같이 나와서, 다시 돌려도 결과 폴더는 그대로)
#       각 폴더: history.csv (epoch 마다 점수), summary.json (최고 시점), val_predictions.csv (최고 시점 예측)
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIRS = {"fixed": ROOT / "checkpoints" / "val_fixed",   # [수정] (나) 검증 1묶음 고정
              "cv": ROOT / "checkpoints" / "val_cv",         # [추가] 12/16 (가) 도 저장 (실시간 예측 검증용)
              "final": ROOT / "checkpoints" / "final"}       # [추가] 12/16 최종 모델 (7명 전부)
RESULT_DIRS = {"fixed": ROOT / "results" / "val_fixed",  # [추가] epoch 기록, (나)
               "cv": ROOT / "results" / "val_cv",        # [추가] (가)
               "final": ROOT / "results" / "final"}      # [추가] 최종 모델 (학습 점수만)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

N_FRAMES = 90                                           # [추가] p2 의 단위 길이
N_MOVES = 12
VAL_PICK_SEED = 71903002                                # [추가] 검증 1묶음 뽑는 시드
SEEDS = [71903002, 20220584, 20030107]                  # [추가] 학습 시드 3개


def sub_label_D(pos):
    """[추가] D: 4분의 1 → 세트 안의 앞 반쪽(1, 3번째 조각) = 0, 뒤 반쪽(2, 4번째 조각) = 1"""
    return np.where(np.isin(pos, [1, 3]), 0, 1)


SIDE_MOVES = [4, 6, 8]                                  # [추가] ⑤ 옆구리 ⑦ 몸통 ⑨ 온몸 (0부터 센 번호)


def head_side(X):
    """[추가] E: 90프레임 동안 머리(코 0번)가 골반 가운데(23·24번)보다 화면 + 쪽이면 1, − 쪽이면 0"""
    x = X.reshape(len(X), N_FRAMES, 33, 3)
    return ((x[:, :, 0, 0] - (x[:, :, 23, 0] + x[:, :, 24, 0]) / 2).mean(axis=1) > 0).astype(int)


# [추가] 라벨 실험: 이름 → (단위, 정답 개수, 세부 라벨 만드는 법 (동작, 위치, 입력))
VARIANTS = {
    "A": ("move", 12, lambda m, p, X: m),
    "B": ("half", 24, lambda m, p, X: m * 2 + (p - 1)),
    "C": ("quarter", 48, lambda m, p, X: m * 4 + (p - 1)),
    "D": ("quarter", 24, lambda m, p, X: m * 2 + sub_label_D(p)),
    "E": ("quarter", 24, lambda m, p, X: m * 2 + np.where(np.isin(m, SIDE_MOVES), head_side(X), sub_label_D(p))),
}
LABEL_EXPERIMENTS = list(VARIANTS)                      # [추가] 12/12 라벨 실험 A~E (all 일 때 돌리는 것)
VARIANTS["E_win"] = ("window", 24, VARIANTS["E"][2])    # [추가] 12/16 어긋난 창으로 학습 (라벨 규칙은 E 그대로)


# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=N_FRAMES * 99, num_classes=2):   # [수정] 30 → 90프레임
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def load_groups():
    """[추가] 학습·검증용 6묶음 이름 (groups.json 순서 = p2 의 묶음 번호)"""
    with open(DATA_DIR / "groups.json", encoding="utf-8") as f:
        return json.load(f)["cv"]


def pick_val_group():
    """[추가] (나) 6묶음 중 검증 1묶음을 시드로 무작위로 (groups.json 순서). 항상 같은 묶음이 나옴"""
    cv = load_groups()
    rng = np.random.default_rng(VAL_PICK_SEED)
    idx = int(rng.integers(len(cv)))
    return idx, cv[idx]


def main(variant, seed, val_idx, mode, epochs=EPOCHS):   # [수정] 검증 묶음·방식, 반복 횟수를 받음
    torch.manual_seed(seed)                              # [수정] 42 → 시드 3개

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    # [수정] 단위별 데이터에서 검증 1묶음만 떼어냄 (같은 사람이 학습·검증에 같이 들어가지 않음)
    unit, num_classes, make_label = VARIANTS[variant]
    per_move = num_classes // N_MOVES                    # 세부 라벨 몇 개가 동작 하나인지
    X = np.load(DATA_DIR / f"{unit}_X_cv.npy")
    move = np.load(DATA_DIR / f"{unit}_move_cv.npy")
    pos = np.load(DATA_DIR / f"{unit}_pos_cv.npy")
    group = np.load(DATA_DIR / f"{unit}_group_cv.npy")
    y = make_label(move, pos, X)
    final = mode == "final"                              # [추가] 최종 모델: 검증 없이 전부 학습, 마지막 epoch 저장
    val_name = "none" if final else load_groups()[val_idx]
    is_val = np.zeros(len(group), bool) if final else group == val_idx
    X_train, y_train = X[~is_val], y[~is_val]
    X_val, y_val = X[is_val], y[is_val]
    val_units = pd.read_csv(DATA_DIR / f"{unit}_units_cv.csv", encoding="utf-8-sig")[is_val]   # p2 와 같은 순서
    print(f"[{mode}] {variant} seed {seed} | 검증 = {val_name} | 학습 {len(y_train)}개, 검증 {len(y_val)}개, 정답 {num_classes}개")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    model = ActionMLP(num_classes=num_classes).to(device)   # [수정] 3 → 라벨 실험의 정답 개수

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    history = []                                         # [추가]
    tag = f"{variant}_seed{seed}" if epochs == EPOCHS else f"{variant}_ep{epochs}_seed{seed}"   # [추가] 30 이 아니면 이름에 표시
    out = RESULT_DIRS[mode] / tag                        # [추가] 결과 폴더
    if mode == "cv":
        out = out / f"val_{val_name}"
    out.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIRS[mode] / (f"{tag}/val_{val_name}.pth" if mode == "cv" else f"{tag}.pth")   # [추가]
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        if final:                                        # [추가] 검증 없음 → 학습 점수만 기록 (저장은 반복이 끝난 뒤)
            history.append([epoch + 1, train_loss / len(train_dataset), train_correct / len(train_dataset),
                            np.nan, np.nan, np.nan])
            print(f"Epoch {epoch + 1:02d}/{epochs} | Train Loss: {history[-1][1]:.4f} | Train Acc: {history[-1][2]:.3f}")
            continue

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_correct_move = 0                             # [추가] 12동작으로 합친 정답 수
        val_pred = []                                    # [추가] 이번 epoch 의 검증 예측

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)
                val_pred.append(logits.argmax(dim=1).cpu().numpy())

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()
                val_correct_move += (                    # [추가] 세부 라벨 → 동작
                    logits.argmax(dim=1) // per_move == y // per_move
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)
        val_acc_move = val_correct_move / len(val_dataset)   # [추가]

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f} | "
            f"Val Acc (12동작): {val_acc_move:.3f}"
        )
        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc, val_acc_move])

        if val_acc_move > best_val_acc:                  # [수정] 고르는 점수 = 12동작 정확도
            best_val_acc = val_acc_move
            best_row = history[-1]
            best_pred = np.concatenate(val_pred)         # [추가] 최고 시점의 예측 (나중에 혼동 행렬용)

            torch.save(                                  # [수정] 12/16 부터 (가) 도 저장
                model.state_dict(),
                model_path                               # [수정] best_mlp.pth → 실험·시드별 (cv 는 검증 묶음별)
            )

    print("\nTraining completed.")
    if final:                                            # [추가] 최종 모델 = 마지막 epoch
        torch.save(model.state_dict(), model_path)
        pd.DataFrame(history, columns=["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_acc_move"]) \
            .to_csv(out / "history.csv", index=False)
        with open(out / "summary.json", "w", encoding="utf-8") as f:
            json.dump({"variant": variant, "unit": unit, "num_classes": num_classes, "seed": seed, "val_mode": mode,
                       "epochs": epochs, "n_train": len(y_train), "saved_epoch": epochs,
                       "train_acc_last": history[-1][2]}, f, indent=2, ensure_ascii=False)
        print(f"최종 모델 저장 (epoch {epochs}): {model_path}")
        return
    print(f"Best validation accuracy (12동작): {best_val_acc:.3f} (epoch {best_row[0]})")

    # [추가] 기록 저장
    pd.DataFrame(history, columns=["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_acc_move"]) \
        .to_csv(out / "history.csv", index=False)
    pred = val_units.reset_index(drop=True).assign(y_true=y_val, y_pred=best_pred,
                                                   move_true=y_val // per_move, move_pred=best_pred // per_move)
    pred.to_csv(out / "val_predictions.csv", index=False, encoding="utf-8-sig")
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"variant": variant, "unit": unit, "num_classes": num_classes, "seed": seed,
                   "val_mode": mode, "epochs": epochs, "val_group": val_name, "n_train": len(y_train), "n_val": len(y_val),
                   "best_epoch": best_row[0], "best_val_acc_move": best_row[5],
                   "val_acc_at_best": best_row[4], "train_acc_at_best": best_row[2]},
                  f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # [추가] python scripts/p3_train_mlp_dosu.py <fixed|cv|final> [A~E|E_win|all] [시드|all] [epoch]  (안 주면 A~E 전부, 30)
    mode = sys.argv[1] if len(sys.argv) > 1 else "fixed"
    variants = [sys.argv[2]] if len(sys.argv) > 2 and sys.argv[2] != "all" else LABEL_EXPERIMENTS
    seeds = [int(sys.argv[3])] if len(sys.argv) > 3 and sys.argv[3] != "all" else SEEDS
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else EPOCHS
    val_list = ([pick_val_group()[0]] if mode == "fixed" else [None] if mode == "final"   # [추가] final = 검증 없음
                else list(range(len(load_groups()))))
    for v in variants:
        for s in seeds:
            for k in val_list:
                main(v, s, k, mode, epochs)
