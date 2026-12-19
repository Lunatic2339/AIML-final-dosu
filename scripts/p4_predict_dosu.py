# [추가] 교수님 p4 복사본 (국군도수체조): 경계를 모르는 영상에서 매 프레임 동작 예측. 바꾼 곳은 [추가] / [수정] 표시
# 교수님 p4: 30프레임 창을 15프레임씩 밀며 예측 → 영상 전체의 확률 평균 → 라벨 1개 (영상 하나 = 동작 하나라는 가정)
# 우리 영상은 2분 반 동안 12동작이 바뀜 → [수정] 창마다 나온 예측을 그 시점의 라벨로 씀
# 12/16 사용자와 하나씩 정한 예측 방법
#   1. 자르기    = (가) 고정 창 밀기
#                  ((나) 경계 먼저 찾기는 창이 4분의 1 조각과 어긋나서 틀리는 게 보이면 시험할 대안)
#   2. 창 길이   = 3초 하나 (검증 7명의 4분의 1 조각: 중간값 3.1초, 90%가 2.4~3.7초)
#                  창 → p2 와 같은 함수 (normalize_unit, 3차 곡선) 로 90프레임 → 학습 때와 같은 모양
#                  (⑩ 2.5초, ⑫ 3.9초가 길이 때문에 틀리면 여러 길이 평균이 대안)
#   3. 미는 간격 = 매 프레임 (모델이 작아서 계산 부담 없음, 동작이 바뀌는 순간을 가장 빨리 잡음)
#   4. 창 위치   = 가운데: 프레임 t 의 라벨 = t−1.5초 ~ t+1.5초 창의 예측
#                  (과거 3초만 보는 창과 예측은 같고 붙이는 시점만 다름. 녹화 영상이라 기다릴 필요 없음.
#                   웹캠으로 진짜 실시간이면 같은 예측을 1.5초 늦게 보여 주면 됨)
#   창 안에서 사람을 0.5초 넘게 놓쳤거나 (p2 와 같은 기준) 영상 처음·끝 1.5초 → 예측 없음 (-1)
#   예측 동작 = 세부 라벨 중 가장 높은 것 → 그 라벨이 속한 동작 (p3 의 12동작 점수와 같은 방법)
# 검증 6묶음 확인 = scripts/check/sliding_val_dosu.py
#   → E (조각으로 학습) 48.5% → E_win (어긋난 창으로 학습) 84.1% → 최종 = E_win (실험은 여기서 닫음)
# [추가] 테스트 (12/16): python scripts/p4_predict_dosu.py test [V]   (기본 E_win, 먼저 p3 final <V>)
#   모델 = 최종 모델 3개 (checkpoints/final/<V>_seed<s>.pth = 7명 전부로 30번 학습)
#   영상 = 1D3 (유튜브, p2 의 test) 와 self1216 (사용자가 직접 찍음). 둘 다 학습·설정 고르기에 한 번도 안 씀 → 한 번만 채점
#   채점 = 검증과 똑같이 매 프레임 (3초 가운데 창), 라벨 있는 프레임만, 예측 없는 프레임은 빼고 수만 셈
#          모델 3개를 각각 채점 → 평균 ± 편차. 데모 모델 = 첫 시드 (71903002) 하나 (테스트 보기 전에 정함)
#   → results/test/<V>_frames.csv (프레임별 예측, 시드별), <V>_summary.txt (영상별 점수, 동작별 점수)
# [추가] 데모 (12/17): python scripts/p4_predict_dosu.py demo [V]   (기본 E_win, 먼저 p3 final <V>)
#   영상 = self1216 (직접 촬영 테스트 영상) 2분 31초 전체, 모델 = 데모 모델 하나 (seed 71903002)
#   원본 영상이 data/raw_videos/ 에 있으면 영상 위에 그림
#   [추가] (12/17 사용자와 정함) 영상이 없으면 (GitHub 레포에는 영상을 안 올림) 영상 자리에 키포인트로 그린 정면 뼈대
#          → 예측·위 상자·아래 시간 띠는 똑같음. 파일 이름 끝에 _skeleton (영상으로 만든 데모를 덮어쓰지 않게)
#   화면 (사용자와 정함): 맨 앞 3초 = 12동작 이름 (번호·한글·영어)
#     영상 위 = 예측 동작 (번호 + 영어) + 확신도, 정답 동작, 맞음 / 틀림 / 정답 없음 (색 + 글자)
#     아래 시간 띠 2줄 = 정답 동작 구간 (번호) / 예측이 맞은 곳 초록·틀린 곳 빨강, 지금 위치 세로선
#   확신도 = 예측한 동작의 확률 (그 동작 세부 라벨 2개 확률의 합). 예측 동작은 테스트 채점과 같음
#   → results/demo/dosu_self1216_demo.mp4 (소리 = 원본, ffmpeg 가 있을 때), 프레임별 예측 csv, 장면 캡처 jpg
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(errors="replace")   # [추가] 윈도우 기본 인코딩(cp949)으로 출력을 파일·파이프에 보내도 '—' 같은 글자 때문에 멈추지 않게
from p2_create_dataset_dosu import normalize_unit, N_FRAMES, MOVES   # [추가] 학습 데이터와 같은 90프레임 맞추기
from p3_train_mlp_dosu import ActionMLP, VARIANTS, SEEDS, N_MOVES    # [수정] 교수님 p3 → 우리 p3

INPUT_DIR = ROOT / "data" / "processed"
FINAL_DIR = ROOT / "checkpoints" / "final"                           # [수정] best_mlp.pth → 최종 모델 3개
TEST_DIR = ROOT / "results" / "test"
TEST_SOURCES = [("dosu_1D3AEkrSjzQ", "dosu_1D3AEkrSjzQ"),           # [수정] 교수님 INPUT_PATH 하나 → 테스트 영상 2개
                ("dosu_self1216", "dosu_self1216")]                 #        (키포인트 이름, 영상 이름)
DEMO_SEED = 71903002                                                 # [추가] 데모에 쓸 모델 (테스트 보기 전에 정함)
CHUNK = 1000                                                         # 창을 1000개씩 만들어 예측 (메모리)

# SEQ_LENGTH = 30
# STRIDE = 15
WINDOW_SEC = 3.0              # [수정] 30프레임 → 3초 (영상 fps 와 상관없이 시간으로 자름)
HALF = WINDOW_SEC / 2         # [추가] 창 위치 = 가운데 → 앞뒤 1.5초
# STRIDE → 매 프레임 (예측할 시각을 프레임마다 줌)


def load_raw_keypoints(name, video):
    """[수정] 교수님: npz 원본 → 여기서는 p2 와 같은 입력 (후처리 F, 시각 = 감지된 프레임 번호 / fps)
    반환: 자세 (T, 33, 3), 그 시각 (T,), fps, 영상 전체 프레임 수"""
    info = pd.read_csv(ROOT / "data" / "dosu_video_info.csv")
    row = info[info["name"] == video].iloc[0]
    fps = float(row["fps"])
    motion = np.load(INPUT_DIR / f"{name}_F.npy")
    t = np.load(INPUT_DIR / f"{name}_frames.npy") / fps
    return motion, t, fps, int(row["total_frames"])


def create_sequences(motion, t, centers):
    """[수정] 교수님: (T, 33, 3) → 30프레임씩 STRIDE 15 로 자름
    여기서는 중심 시각마다 앞뒤 1.5초 창 → 90프레임 (p2 normalize_unit)
    반환: (쓸 수 있는 창 수, 90, 99), 시각마다 창을 쓸 수 있는지 (True/False)"""
    sequences, ok = [], []
    for c in centers:
        x, _ = normalize_unit(t, motion, c - HALF, c + HALF)
        ok.append(x is not None)
        if x is not None:
            sequences.append(x)
    return np.asarray(sequences, dtype=np.float32).reshape(-1, N_FRAMES, 99), np.asarray(ok)


def predict_frames(model, X, per_move, device="cpu", move_conf=False):
    """[수정] 교수님: 모든 창의 확률 평균 → 라벨 1개
    여기서는 창마다 따로: 세부 라벨 중 가장 높은 것 → 동작 (0~11), 그 세부 라벨의 확률
    [추가] move_conf=True (데모 화면용): 확률 = 예측한 동작의 세부 라벨 확률 합 (예측 동작은 똑같음)"""
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X).to(device)), dim=1).cpu().numpy()
    pred = prob.argmax(axis=1) // per_move
    if move_conf:
        return pred, prob.reshape(len(prob), -1, per_move).sum(axis=2)[np.arange(len(prob)), pred]
    return pred, prob.max(axis=1)


def frame_truth(quarters, name, times):
    """[추가] 프레임마다 정답 동작 (0~11), 라벨이 없으면 -1 (scripts/check/sliding_val_dosu.py 와 같은 규칙)"""
    q = quarters[quarters["source"] == name]
    spans = q.groupby(["label", "occurrence"]).agg(start=("start", "min"), end=("end", "max")).reset_index()
    truth = np.full(len(times), -1)
    for r in spans.itertuples():
        truth[(times >= r.start) & (times < r.end)] = r.label - 1
    return truth


def predict_sources(models, sources, quarters, per_move):
    """[추가] 영상마다 매 프레임 예측 (모델 여러 개가 같은 창을 씀)
    models = {이름: 모델}, sources = [(키포인트 이름, 영상 이름)]
    반환: 프레임 표 (source, model, frame, time, move_true, move_pred (-1 = 예측 없음), conf)"""
    out = []
    for name, video in sources:
        motion, t, fps, total = load_raw_keypoints(name, video)
        times = np.arange(total) / fps
        truth = frame_truth(quarters, name, times)
        pred = {k: np.full(total, -1) for k in models}
        conf = {k: np.full(total, np.nan) for k in models}
        for idx in np.array_split(np.arange(total), int(np.ceil(total / CHUNK))):
            X, ok = create_sequences(motion, t, times[idx])
            for k, m in models.items():
                p, c = predict_frames(m, X, per_move)
                pred[k][idx[ok]], conf[k][idx[ok]] = p, c
        for k in models:
            out.append(pd.DataFrame({"source": name, "model": k, "frame": np.arange(total), "time": times.round(3),
                                     "move_true": truth, "move_pred": pred[k], "conf": conf[k].round(4)}))
    return pd.concat(out, ignore_index=True)


def pm(s):
    """평균 ± 편차 (%)"""
    return f"{np.mean(s) * 100:.1f} ± {np.std(s, ddof=1) * 100:.1f}"


def summarize(f):
    """[추가] 프레임 표 → 영상·모델별 점수 (라벨 있는 프레임 중 예측 있는 것만), 동작별 점수 (모델 평균)"""
    lab = f[f["move_true"] >= 0]
    has = lab[lab["move_pred"] >= 0].assign(correct=lambda d: d["move_true"] == d["move_pred"])
    per_model = has.groupby(["source", "model"], sort=False)["correct"].mean().unstack()
    counts = pd.DataFrame({"n_label_frames": lab.groupby("source", sort=False)["frame"].nunique(),
                           "n_no_pred": (lab["move_pred"] < 0).groupby(lab["source"], sort=False).sum()
                           // lab["model"].nunique()})
    per_move = (has.groupby(["source", "model", "move_true"])["correct"].mean()
                .groupby(["source", "move_true"]).mean().unstack(0) * 100).round(1)
    per_move.index = [f"{i + 1:02d} {MOVES[i]}" for i in per_move.index]
    return per_model, counts, per_move


def evaluate_test(variant="E_win"):
    """[추가] 최종 모델 3개로 테스트 영상 2개를 매 프레임 채점 (한 번만)"""
    _, num_classes, _ = VARIANTS[variant]
    per_move = num_classes // N_MOVES
    models = {}
    for s in SEEDS:
        m = ActionMLP(num_classes=num_classes)
        m.load_state_dict(torch.load(FINAL_DIR / f"{variant}_seed{s}.pth", map_location="cpu", weights_only=True))
        models[s] = m
    quarters = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    f = predict_sources(models, TEST_SOURCES, quarters, per_move)
    f.to_csv(TEST_DIR / f"{variant}_frames.csv", index=False, encoding="utf-8-sig")

    per_model, counts, per_move_acc = summarize(f)
    both = per_model.mean(axis=0)                        # 모델마다 두 영상 평균
    lines = [f"테스트 ({variant} 최종 모델 3개, 3초 가운데 창, 매 프레임) — 1D3·self1216, 학습·설정 고르기에 안 쓴 영상", "",
             "표 1. 영상별 12동작 프레임 정답률 (모델 3개 평균 ± 편차, %)"]
    for src in per_model.index:
        lines.append(f"  {src:20s}: {pm(per_model.loc[src])}   (데모 모델 seed {DEMO_SEED}: "
                     f"{per_model.loc[src, DEMO_SEED] * 100:.1f})   라벨 프레임 {counts.loc[src, 'n_label_frames']}, "
                     f"예측 없음 {counts.loc[src, 'n_no_pred']}")
    lines += [f"  {'두 영상 평균':20s}: {pm(both)}   (데모 모델: {both[DEMO_SEED] * 100:.1f})", "",
              "표 2. 동작별 프레임 정답률 (그 동작 프레임 중 맞힌 비율, 모델 3개 평균, %)", per_move_acc.to_string(), ""]
    (TEST_DIR / f"{variant}_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- [추가] 데모 영상
EN_MOVES = ["Leg", "Arm", "Neck", "Chest", "Side", "Back-belly", "Trunk", "Arm-leg 1",
            "Whole-body", "Jump", "Arm-leg 2", "Breathing"]          # 보고서·혼동 행렬과 같은 영어 이름
DEMO_SOURCE = ("dosu_self1216", "dosu_self1216")                    # (키포인트 이름, 영상 이름)
VIDEO_DIR = ROOT / "data" / "raw_videos"
DEMO_DIR = ROOT / "results" / "demo"
TITLE_SEC = 3                                                        # 맨 앞 동작 이름 자막
PANEL_H = 300                                                        # 아래 시간 띠 높이 (px)
GOOD, BAD, NONE = (10, 172, 35), (220, 60, 61), (110, 119, 129)      # 맞음 / 틀림 / 정답·예측 없음 (상태 색, 글자와 함께)
BG, TEXT, MUTED, TRACK = (31, 35, 40), (255, 255, 255), (208, 215, 222), (45, 51, 59)
SPAN_TONES = [(89, 99, 110), (118, 131, 144)]                        # 정답 줄 동작 구간 (번갈아)
FONT_FILES = ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",       # Windows 맑은 고딕
              "/System/Library/Fonts/AppleSDGothicNeo.ttc",                            # macOS
              "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",                   # Linux 나눔
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]
SKELETON_W, SKELETON_H = 1080, 1920                                  # [추가] 영상이 없을 때 뼈대 화면 크기 (px, self1216 영상과 같음)
BODY = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),        # MediaPipe 33점 연결
        (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
        (15, 17), (15, 19), (17, 19), (15, 21), (16, 18), (16, 20), (18, 20), (16, 22)]
FACE = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]


def load_font(size):
    """한글이 되는 글꼴 (없으면 기본 글꼴 → 한글 이름은 빼고 영어만)"""
    from PIL import ImageFont
    for f in FONT_FILES:
        if Path(f).exists():
            return ImageFont.truetype(f, size), True
    return ImageFont.load_default(size), False


def move_name(m):
    return f"{m + 1:02d} {EN_MOVES[m]}" if m >= 0 else "-"


def title_card(W, H):
    """맨 앞 자막: 12동작 이름 (번호 · 한글 · 영어). 모델 설명은 넣지 않음 (가이드)"""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    big, korean = load_font(60)
    mid, _ = load_font(44)
    small, _ = load_font(34)
    d.text((80, 250), "ROK Army Calisthenics", font=big, fill=TEXT)
    d.text((80, 340), ("국군도수체조 · " if korean else "") + "12 moves", font=mid, fill=MUTED)
    for i in range(N_MOVES):
        y = 500 + i * 100
        d.text((80, y), f"{i + 1:02d}", font=mid, fill=MUTED)
        if korean:
            d.text((190, y), MOVES[i], font=mid, fill=TEXT)
        d.text((540 if korean else 190, y), EN_MOVES[i], font=mid, fill=TEXT)
    d.text((80, H - 200), "Unseen test video (self-recorded)", font=small, fill=MUTED)
    return np.asarray(img)


def timeline_panel(W, total, fps, spans, status):
    """아래 시간 띠 (움직이지 않는 부분): 정답 줄 = 동작 구간 번호, 예측 줄 = 맞음 초록 / 틀림 빨강 / 없음 회색"""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, PANEL_H), BG)
    d = ImageDraw.Draw(img)
    label, _ = load_font(30)
    num, _ = load_font(26)
    small, _ = load_font(26)
    x0, x1 = 150, W - 40
    to_x = lambda sec: x0 + (x1 - x0) * sec / (total / fps)
    for y, name in [(40, "True"), (120, "Pred")]:
        d.rectangle([x0, y, x1, y + 60], fill=TRACK)
        d.text((30, y + 12), name, font=label, fill=MUTED)
    for k, r in enumerate(spans.itertuples()):           # 정답 동작 구간
        a, b = to_x(r.start), to_x(r.end)
        d.rectangle([a, 40, b - 2, 100], fill=SPAN_TONES[k % 2])   # 2px 틈으로 구간 나눔
        if b - a > 34:
            d.text(((a + b) / 2, 70), f"{r.label}", font=num, fill=TEXT, anchor="mm")
    for x in range(x0, x1):                              # 예측 줄: 픽셀마다 그 시각 프레임의 맞음/틀림
        i = min(int((x - x0 + 0.5) / (x1 - x0) * total), total - 1)
        d.line([x, 120, x, 180], fill={1: GOOD, 2: BAD}.get(int(status[i]), TRACK))
    lx = x0
    for color, text in [(GOOD, "correct"), (BAD, "wrong"), (NONE, "no label / no prediction")]:
        d.rectangle([lx, 220, lx + 24, 244], fill=color)
        d.text((lx + 34, 232), text, font=small, fill=MUTED, anchor="lm")
        lx += 60 + d.textlength(text, font=small)
    return np.asarray(img), to_x


def draw_frame(frame, i, total, fps, pred, conf, truth, status, panel, to_x, fonts):
    """영상 한 장 + 위 상자 (예측·확신도·정답·맞음/틀림) + 아래 시간 띠 (지금 위치)"""
    from PIL import Image, ImageDraw
    W = frame.shape[1]
    box = frame[30:260, 30:W - 30].astype(np.float32) * 0.35          # 상자 자리를 어둡게
    img = Image.fromarray(np.vstack([frame, panel]))
    img.paste(Image.fromarray(box.astype(np.uint8)), (30, 30))
    d = ImageDraw.Draw(img)
    color, word = {1: (GOOD, "CORRECT"), 2: (BAD, "WRONG")}.get(int(status[i]), (NONE, "NO LABEL" if truth[i] < 0 else "NO PRED"))
    d.text((60, 52), "PRED", font=fonts["s"], fill=MUTED)
    d.text((60, 82), move_name(pred[i]), font=fonts["b"], fill=TEXT)
    if pred[i] >= 0:
        d.text((W - 60, 82), f"{conf[i] * 100:.0f}%", font=fonts["b"], fill=TEXT, anchor="ra")
    d.text((60, 192), "TRUE", font=fonts["s"], fill=MUTED)
    d.text((160, 182), move_name(truth[i]), font=fonts["m"], fill=TEXT)
    w = d.textlength(word, font=fonts["s"]) + 50
    d.rounded_rectangle([W - 60 - w, 178, W - 60, 238], radius=10, fill=color)
    d.text((W - 60 - w / 2, 208), word, font=fonts["s"], fill=TEXT, anchor="mm")
    H = frame.shape[0]
    x = to_x(i / fps)
    d.line([x, H + 30, x, H + 190], fill=TEXT, width=4)              # 지금 위치
    sec, tot = int(i / fps), int(total / fps)
    d.text((W - 40, H + 232), f"{sec // 60}:{sec % 60:02d} / {tot // 60}:{tot % 60:02d}", font=fonts["s"], fill=MUTED, anchor="rm")
    return np.asarray(img)


def longest_run_middle(mask):
    """True 가 가장 길게 이어지는 구간의 가운데 프레임 (장면 캡처용)"""
    best, start, best_mid = 0, None, None
    for i, v in enumerate(np.r_[mask, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best:
                best, best_mid = i - start, (start + i) // 2
            start = None
    return best_mid


def skeleton_frames(motion, frames, total, W, H):
    """[추가] 원본 영상이 없을 때: 영상 한 장 대신 키포인트 (후처리 F) 로 그린 정면 뼈대를 한 장씩 만듦
    x = 좌우 (영상과 같은 방향), y = 바닥에서 높이. 배율은 영상 전체에 하나 (뛰기·숙이기가 그대로 보이게)
    사람을 놓친 프레임은 바닥만 그림"""
    from PIL import Image, ImageDraw
    top, bottom, margin = 320, H - 140, 80                            # 위 상자 (30~260px) 밑부터 바닥선까지
    x_lo, x_hi = np.percentile(motion[..., 0], [0.5, 99.5])
    y_hi = np.percentile(motion[..., 1], 99.5)
    scale = min((bottom - top) / y_hi, (W - 2 * margin) / (x_hi - x_lo))
    cx = (x_lo + x_hi) / 2
    note, _ = load_font(28)
    row_of = {int(f): k for k, f in enumerate(frames)}                 # 영상 프레임 번호 → 자세 줄
    for i in range(total):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.line([margin, bottom, W - margin, bottom], fill=TRACK, width=4)                # 바닥 (높이 0)
        k = row_of.get(i)
        if k is not None:
            pts = [(W / 2 + (x - cx) * scale, bottom - y * scale) for x, y, _ in motion[k]]
            (ax, ay), (bx, by) = pts[7], pts[8]                                           # 머리 = 두 귀 가운데 원
            r = max(0.6 * np.hypot(ax - bx, ay - by), 30)
            d.ellipse([(ax + bx) / 2 - r, (ay + by) / 2 - r, (ax + bx) / 2 + r, (ay + by) / 2 + r], outline=MUTED, width=6)
            for a, b in FACE:
                d.line([pts[a], pts[b]], fill=MUTED, width=3)
            for a, b in BODY:
                d.line([pts[a], pts[b]], fill=MUTED, width=8)
            for x, y in pts[11:]:
                d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=TEXT)
        d.text((40, H - 60), "Skeleton view from keypoints (raw video is not in the repo)", font=note, fill=MUTED, anchor="lm")
        yield np.asarray(img)


def make_demo(variant="E_win"):
    """[추가] 데모 영상: self1216 을 데모 모델로 매 프레임 예측해서 화면에 표시"""
    import shutil
    import subprocess
    import cv2
    _, num_classes, _ = VARIANTS[variant]
    per_move = num_classes // N_MOVES
    model = ActionMLP(num_classes=num_classes)
    model.load_state_dict(torch.load(FINAL_DIR / f"{variant}_seed{DEMO_SEED}.pth", map_location="cpu", weights_only=True))
    name, video = DEMO_SOURCE
    quarters = pd.read_csv(ROOT / "data" / "dosu_labels_quarters.csv", encoding="utf-8-sig")

    # 1. 매 프레임 예측 (테스트 채점과 같은 창·같은 모델)
    motion, t, fps, total = load_raw_keypoints(name, video)
    times = np.arange(total) / fps
    truth = frame_truth(quarters, name, times)
    pred, conf = np.full(total, -1), np.full(total, np.nan)
    for idx in np.array_split(np.arange(total), int(np.ceil(total / CHUNK))):
        X, ok = create_sequences(motion, t, times[idx])
        p, c = predict_frames(model, X, per_move, move_conf=True)
        pred[idx[ok]], conf[idx[ok]] = p, c
    status = np.where((truth < 0) | (pred < 0), 0, np.where(pred == truth, 1, 2))   # 0 없음, 1 맞음, 2 틀림
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame": np.arange(total), "time": times.round(3), "move_true": truth, "move_pred": pred,
                  "conf_move": conf.round(4)}).to_csv(DEMO_DIR / f"{name}_{variant}_seed{DEMO_SEED}.csv", index=False)
    print(f"데모 모델 (seed {DEMO_SEED}) {name} 프레임 정답률 {np.mean(status[status > 0] == 1) * 100:.1f}% "
          f"(라벨 있고 예측 있는 프레임 {np.sum(status > 0)}개)")

    # 2. 그리기
    q = quarters[quarters["source"] == name]
    spans = q.groupby(["label", "occurrence"]).agg(start=("start", "min"), end=("end", "max")).reset_index().sort_values("start")
    video_path = VIDEO_DIR / f"{video}.mp4"
    has_video = video_path.exists()                                   # [추가] 없으면 뼈대 그림 (GitHub 레포)
    if has_video:
        cap = cv2.VideoCapture(str(video_path))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        def read_video():
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        source_frames, suffix = read_video(), ""
    else:
        W, H = SKELETON_W, SKELETON_H
        source_frames = skeleton_frames(motion, np.load(INPUT_DIR / f"{name}_frames.npy"), total, W, H)
        suffix = "_skeleton"
        print(f"원본 영상이 없음 ({VIDEO_DIR.name}/{video_path.name}) → 영상 자리에 키포인트 뼈대를 그림")
    panel, to_x = timeline_panel(W, total, fps, spans, status)
    fonts = {"b": load_font(64)[0], "m": load_font(44)[0], "s": load_font(30)[0]}
    snaps = {"title": -1, "correct": longest_run_middle(status == 1), "wrong": longest_run_middle(status == 2)}

    out = DEMO_DIR / f"{name}_demo{suffix}.mp4"
    ff = shutil.which("ffmpeg")
    if ff:   # H.264 + 원본 소리 (자막 3초만큼 늦춤)
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H + PANEL_H}", "-r", f"{fps}", "-i", "-"]
        if has_video:   # [추가] 영상이 없으면 소리도 없음
            cmd += ["-itsoffset", f"{TITLE_SEC}", "-i", str(video_path), "-map", "0:v", "-map", "1:a?"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                "-preset", "medium", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        write = lambda img: proc.stdin.write(np.ascontiguousarray(img).tobytes())
    else:    # ffmpeg 가 없으면 OpenCV 로 (소리 없음)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H + PANEL_H))
        write = lambda img: writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("ffmpeg 가 없어서 소리 없이 저장")

    card = title_card(W, H + PANEL_H)
    for _ in range(int(round(TITLE_SEC * fps))):
        write(card)
    cv2.imwrite(str(DEMO_DIR / f"snap_title{suffix}.jpg"), cv2.cvtColor(card, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    i = 0
    for frame in source_frames:            # [수정] 영상 한 장 또는 뼈대 한 장
        if i >= total:
            break
        img = draw_frame(frame, i, total, fps, pred, conf, truth, status, panel, to_x, fonts)
        write(img)
        for k, v in snaps.items():
            if v == i:
                cv2.imwrite(str(DEMO_DIR / f"snap_{k}{suffix}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        i += 1
    if has_video:
        cap.release()
    if ff:
        proc.stdin.close()
        proc.wait()
    else:
        writer.release()
    print(f"영상 프레임 {i}/{total}개 → {out} ({(i + TITLE_SEC * fps) / fps:.1f}초)")
    print(f"장면 캡처: 맞음 {snaps['correct'] / fps:.1f}초, 틀림 {snaps['wrong'] / fps:.1f}초 (영상 시간, 자막 3초 빼고)")


if __name__ == "__main__":
    # [추가] python scripts/p4_predict_dosu.py <test|demo> [V]   (기본 E_win)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    v = sys.argv[2] if len(sys.argv) > 2 else "E_win"
    if cmd == "test":
        evaluate_test(v)
    elif cmd == "demo":
        make_demo(v)
    else:
        print("사용법: python scripts/p4_predict_dosu.py <test|demo> [V]")
