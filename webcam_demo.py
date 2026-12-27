import os
import time
import pickle
import unicodedata
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from PIL import Image, ImageDraw, ImageFont

NUM_CLASSES = 100
TARGET_FRAMES = 16
INPUT_SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

MODEL_PATH = "final/best_model.pth" if os.path.exists("final/best_model.pth") else "best_model.pth"
LABEL_MAPPING_PATH = "dataset/label_mapping.pkl"


class CRNN(nn.Module):
    def __init__(self, num_classes=100, hidden_size=256):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.cnn = nn.Sequential(*list(resnet.children())[:-2])
        self.feature_dim = 512
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.rnn = nn.LSTM(self.feature_dim, hidden_size, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        B, T, C, H, W = x.size()
        x = x.view(B * T, C, H, W)
        features = self.cnn(x)
        pooled = self.pool(features).squeeze(-1).squeeze(-1)
        seq = pooled.view(B, T, self.feature_dim)
        rnn_out, _ = self.rnn(seq)
        final = rnn_out[:, -1, :]
        return self.fc(final)


def load_font(size=24):
    for font_path in [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ]:
        if os.path.exists(font_path):
            return ImageFont.truetype(font_path, size)
    return ImageFont.load_default()


def center_crop_resize(frame_bgr, size=INPUT_SIZE):
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = frame_bgr[y0:y0 + side, x0:x0 + side]
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), (x0, y0, side)


def predict_clip(model, frames_rgb, idx_to_label, device):
    arr = np.stack(frames_rgb, axis=0)  # (T, H, W, C)
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    tensor = (tensor - MEAN) / STD
    tensor = tensor.unsqueeze(0).to(device)  # (1, T, C, H, W)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
        top_probs, top_idxs = torch.topk(probs, k=3)

    return [
        (idx_to_label[idx.item()], prob.item() * 100.0)
        for idx, prob in zip(top_idxs, top_probs)
    ]


def draw_overlay(frame_bgr, crop_box, top3, status_text, font_lg, font_sm):
    x0, y0, side = crop_box
    cv2.rectangle(frame_bgr, (x0, y0), (x0 + side, y0 + side), (0, 220, 120), 2)

    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil, "RGBA")

    # Top banner
    draw.rectangle([(0, 0), (img_pil.width, 130)], fill=(15, 20, 30, 190))
    draw.text((16, 10), status_text, font=font_sm, fill=(180, 220, 255))

    if top3:
        best_label, best_conf = top3[0]
        color = (80, 255, 140) if best_conf >= 50 else (255, 210, 80)
        draw.text((16, 38), f"Dự đoán: {best_label} ({best_conf:.1f}%)", font=font_lg, fill=color)
        others = "  |  ".join([f"{lbl}: {p:.1f}%" for lbl, p in top3[1:]])
        draw.text((16, 82), f"Khác: {others}", font=font_sm, fill=(210, 210, 210))
    else:
        draw.text((16, 45), "Đang thu thập đủ 16 frame...", font=font_lg, fill=(255, 210, 80))

    # Bottom help bar
    h = img_pil.height
    draw.rectangle([(0, h - 34), (img_pil.width, h)], fill=(15, 20, 30, 190))
    draw.text(
        (16, h - 28),
        "[SPACE] Ghi 1 cử chỉ (~2s)   |   [R] Chế độ liên tục   |   [Q] Thoát",
        font=font_sm,
        fill=(220, 220, 220),
    )

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model from: {MODEL_PATH} (device={device})")

    with open(LABEL_MAPPING_PATH, "rb") as f:
        raw_mapping = pickle.load(f)
    idx_to_label = {v: unicodedata.normalize("NFC", k) for k, v in raw_mapping.items()}

    model = CRNN(num_classes=NUM_CLASSES, hidden_size=256)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Không mở được camera laptop (VideoCapture(0)).")

    font_lg = load_font(26)
    font_sm = load_font(17)

    buffer = deque(maxlen=TARGET_FRAMES)
    sample_interval = 0.12  # ~1.9s for 16 frames (matches ~9-10 fps training videos)
    last_sample_t = 0.0
    frame_counter = 0

    mode = "realtime"  # "realtime" or "recording" or "locked"
    record_frames = []
    top3 = []

    print("Camera đã sẵn sàng! Nhấn Q hoặc Esc để thoát.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_224, crop_box = center_crop_resize(frame, INPUT_SIZE)
        now = time.time()

        if mode == "realtime":
            if now - last_sample_t >= sample_interval:
                buffer.append(rgb_224)
                last_sample_t = now
                frame_counter += 1
                if len(buffer) == TARGET_FRAMES and frame_counter % 4 == 0:
                    top3 = predict_clip(model, list(buffer), idx_to_label, device)
            status = f"Chế độ: LIÊN TỤC ({len(buffer)}/{TARGET_FRAMES} frames)"

        elif mode == "recording":
            if now - last_sample_t >= sample_interval:
                record_frames.append(rgb_224)
                last_sample_t = now
            status = f"Đang ghi cử chỉ... {len(record_frames)}/{TARGET_FRAMES}"
            if len(record_frames) == TARGET_FRAMES:
                top3 = predict_clip(model, record_frames, idx_to_label, device)
                mode = "locked"

        else:  # locked
            status = "Đã khóa kết quả (nhấn SPACE để thử lại, R để bật liên tục)"

        display = draw_overlay(frame.copy(), crop_box, top3, status, font_lg, font_sm)
        cv2.imshow("Sign Language Recognition (CRNN)", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            record_frames = []
            last_sample_t = 0.0
            mode = "recording"
        elif key in (ord("r"), ord("R")):
            buffer.clear()
            mode = "realtime"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
