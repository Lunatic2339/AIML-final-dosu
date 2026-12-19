# [추가] 실패 분석 2 (12/17): 틀린 장면을 영상으로 다시 보기 (채점기준: "틀린 클립을 다시 보고 원인을 데이터·모델 쪽에서")
#   혼동 행렬 (confusion_frames_dosu.py) 에서 고른 3개
#     case1 = 1D3 ② 팔운동 (19%, → ④ 가슴 35% · ⑫ 숨쉬기 30%)           테스트 영상, 동작 하나를 거의 통째로 놓침
#     case2 = self1216 ⑥ 등배운동 (56%, → ③ 목 29%)                      직접 찍은 영상에서 새로 생긴 가장 큰 쌍
#     case3 = 검증 ④ 가슴운동 → ⑧ 팔다리운동1 (13%) — 사람별로 보니 9FJ 혼자 52% (나머지 0~12%)
#   한 줄 = 한 사람의 한 동작, 4분의 1 조각마다 1/3·2/3 지점 2장 = 8장. 장면마다 그 순간의 예측 (맞음 초록 / 틀림 빨강)
#   예측: 테스트 영상 = 데모 모델 (seed 71903002, results/test/E_win_frames.csv),
#         검증 사람 = 그 사람을 빼고 학습한 같은 시드 모델 (results/sliding_val/E_win_seed71903002.csv)
#   비교 기준 사람 = 3bq (검증 점수가 가장 높은 사람, 정면·한 명)
#   새 학습·예측 없음
# 실행: final_project 폴더에서  python scripts/check/failure_clips_dosu.py
#       → results/failure/case1_1D3_arm.jpg, case2_self1216_backbelly.jpg, case3_9FJ_chest.jpg
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "results" / "failure"
VIDEO_DIR = ROOT / "data" / "raw_videos"
SEED = 71903002
MOVES = ["Leg", "Arm", "Neck", "Chest", "Side", "Back-belly", "Trunk", "Arm-leg 1",
         "Whole-body", "Jump", "Arm-leg 2", "Breathing"]
GOOD, BAD, NONE = (10, 172, 35), (220, 60, 61), (110, 119, 129)
BG, TEXT, MUTED = (255, 255, 255), (31, 35, 40), (89, 99, 110)
THUMB_H = 300
FONT = "C:/Windows/Fonts/malgun.ttf"

# (줄 제목, 키포인트 이름, 영상 이름, 동작 번호 1~12, 몇 번째 반복, 가로 자르기 (왼쪽, 오른쪽 비율))
CASES = {
    "case1_1D3_arm": ("Case 1 — Test 1D3: 02 Arm is read as 04 Chest / 12 Breathing", [
        ("1D3  02 Arm (test)", "dosu_1D3AEkrSjzQ", "dosu_1D3AEkrSjzQ", 2, 1, (0.2, 0.8)),
        ("3bq  02 Arm (reference)", "dosu_3bqXGMrfY4U", "dosu_3bqXGMrfY4U", 2, 1, (0.2, 0.8)),
        ("3bq  04 Chest", "dosu_3bqXGMrfY4U", "dosu_3bqXGMrfY4U", 4, 1, (0.2, 0.8)),
        ("3bq  12 Breathing", "dosu_3bqXGMrfY4U", "dosu_3bqXGMrfY4U", 12, 1, (0.2, 0.8))]),
    "case2_self1216_backbelly": ("Case 2 — Test self1216: 06 Back-belly is read as 03 Neck", [
        ("self1216  06 Back-belly (test)", "dosu_self1216", "dosu_self1216", 6, 1, None),
        ("3bq  06 Back-belly (reference)", "dosu_3bqXGMrfY4U", "dosu_3bqXGMrfY4U", 6, 1, (0.2, 0.8)),
        ("self1216  03 Neck", "dosu_self1216", "dosu_self1216", 3, 1, None)]),
    "case3_9FJ_chest": ("Case 3 — Validation 9FJ: 04 Chest is read as 08 Arm-leg 1", [
        ("9FJ  04 Chest (validation)", "dosu_9FJvLKJk2Sw", "dosu_9FJvLKJk2Sw", 4, 1, (0.2, 0.8)),
        ("9FJ  08 Arm-leg 1", "dosu_9FJvLKJk2Sw", "dosu_9FJvLKJk2Sw", 8, 1, (0.2, 0.8)),
        ("3bq  04 Chest (reference)", "dosu_3bqXGMrfY4U", "dosu_3bqXGMrfY4U", 4, 1, (0.2, 0.8))]),
}


def load_preds():
    """키포인트 이름 → 매 프레임 예측 동작 (0~11, -1 = 없음), 정답"""
    test = pd.read_csv(ROOT / "results" / "test" / "E_win_frames.csv", encoding="utf-8-sig")
    val = pd.read_csv(ROOT / "results" / "sliding_val" / f"E_win_seed{SEED}.csv", encoding="utf-8-sig")
    f = pd.concat([test[test["model"] == SEED].drop(columns="model"), val.drop(columns=["group", "conf"])], ignore_index=True)
    return {s: d.sort_values("frame") for s, d in f.groupby("source")}


def grab(cap, fps, t, crop):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, img = cap.read()
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if crop:
        w = img.shape[1]
        img = img[:, int(w * crop[0]):int(w * crop[1])]
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * THUMB_H / h), THUMB_H))


def row_images(title, name, video, label, occ, crop, quarters, preds, fonts):
    q = quarters[(quarters["source"] == name) & (quarters["label"] == label) & (quarters["occurrence"] == occ)].sort_values("quarter")
    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{video}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    p = preds[name]
    tiles = []
    for r in q.itertuples():
        for frac in (1 / 3, 2 / 3):
            t = r.start + (r.end - r.start) * frac
            img = Image.fromarray(grab(cap, fps, t, crop))
            k = int(round(t * fps))
            row = p[p["frame"] == k].iloc[0]
            pred = int(row["move_pred"])
            color = NONE if pred < 0 else (GOOD if pred == label - 1 else BAD)
            tile = Image.new("RGB", (img.width, img.height + 70), BG)
            tile.paste(img, (0, 70))
            d = ImageDraw.Draw(tile)
            d.text((6, 4), f"Q{r.quarter} · {t:.1f}s", font=fonts["s"], fill=MUTED)
            d.rectangle([0, 34, img.width, 68], fill=color)
            d.text((6, 51), "pred " + (f"{pred + 1:02d} {MOVES[pred]}" if pred >= 0 else "-"), font=fonts["s"], fill=(255, 255, 255), anchor="lm")
            tiles.append(tile)
    cap.release()
    return title, tiles


def make_sheet(key, title, rows, quarters, preds, fonts):
    built = [row_images(*r, quarters, preds, fonts) for r in rows]
    gap, label_h = 8, 44
    W = max(sum(t.width for t in tiles) + gap * (len(tiles) - 1) for _, tiles in built) + 40
    H = 70 + sum(label_h + tiles[0].height + 24 for _, tiles in built)
    sheet = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(sheet)
    d.text((20, 18), title, font=fonts["b"], fill=TEXT)
    y = 70
    for row_title, tiles in built:
        d.text((20, y + 6), row_title, font=fonts["m"], fill=TEXT)
        y += label_h
        x = 20
        for t in tiles:
            sheet.paste(t, (x, y))
            x += t.width + gap
        y += tiles[0].height + 24
    sheet.save(OUT_DIR / f"{key}.jpg", quality=88)
    print("saved", OUT_DIR / f"{key}.jpg")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    quarters = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    preds = load_preds()
    fonts = {"b": ImageFont.truetype(FONT, 30), "m": ImageFont.truetype(FONT, 24), "s": ImageFont.truetype(FONT, 20)}
    for key, (title, rows) in CASES.items():
        make_sheet(key, title, rows, quarters, preds, fonts)


if __name__ == "__main__":
    main()
