import argparse
import os
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from sign_models import (
    INPUT_SIZE,
    LANDMARK_FRAMES,
    NUM_CLASSES,
    RGB_FRAMES,
    BaselineCRNN,
    ImprovedRGBNet,
    LandmarkBiLSTM,
    MediaPipeExtractor,
    PoseAlignedFramer,
    frames_to_rgb_tensor,
    load_label_mapping,
    maybe_denoise_rgb,
    read_clean_video_frames,
    sample_frames_uniform,
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
POSE_CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def load_font(size=24):
    for font_path in [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ]:
        if os.path.exists(font_path):
            return ImageFont.truetype(font_path, size)
    return ImageFont.load_default()


class SignPredictorEngine:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.label_to_idx, self.idx_to_label = load_label_mapping("dataset/label_mapping.pkl")
        self.mp_ext = MediaPipeExtractor()
        self.framer = PoseAlignedFramer(ema_alpha=0.20)

        self.models = {}
        # 1. Improved RGB model
        if os.path.exists("final/improved_rgb_model.pth"):
            m = ImprovedRGBNet(num_classes=NUM_CLASSES, hidden_size=256, pretrained=False)
            ckpt = torch.load("final/improved_rgb_model.pth", map_location=self.device)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            m.load_state_dict(state)
            m.to(self.device).eval()
            self.models["improved_rgb"] = m

        # 2. Landmark BiLSTM model
        if os.path.exists("final/landmark_model.pth"):
            m = LandmarkBiLSTM(num_classes=NUM_CLASSES, hidden_size=256)
            ckpt = torch.load("final/landmark_model.pth", map_location=self.device)
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            m.load_state_dict(state)
            m.to(self.device).eval()
            self.models["landmark"] = m

        # 3. Baseline CRNN
        base_path = "final/best_model.pth" if os.path.exists("final/best_model.pth") else "best_model.pth"
        if os.path.exists(base_path):
            m = BaselineCRNN(num_classes=NUM_CLASSES, hidden_size=256)
            m.load_state_dict(torch.load(base_path, map_location=self.device))
            m.to(self.device).eval()
            self.models["baseline"] = m

        # Select best available default backend
        if "improved_rgb" in self.models and "landmark" in self.models:
            self.backend = "hybrid"
        elif "landmark" in self.models:
            self.backend = "landmark"
        elif "improved_rgb" in self.models:
            self.backend = "improved_rgb"
        else:
            self.backend = "baseline"

    def close(self):
        self.mp_ext.close()

    def set_backend(self, name):
        if name == "hybrid" and ("improved_rgb" in self.models or "baseline" in self.models) and "landmark" in self.models:
            self.backend = "hybrid"
        elif name in self.models:
            self.backend = name

    def predict_from_buffers(self, rgb_224_list, static_lm_list, rgb_weight=0.38):
        """
        rgb_224_list: list/array of RGB (224,224,3) frames (>= 8 frames)
        static_lm_list: list/array of (288,) static landmark vectors (>= 8 frames)
        Returns probs tensor (100,) on CPU and top-3 [(label, pct), ...].
        """
        rgb_arr = sample_frames_uniform(np.stack(rgb_224_list, axis=0), RGB_FRAMES)
        x_rgb = frames_to_rgb_tensor(rgb_arr, INPUT_SIZE).unsqueeze(0).to(self.device)

        lm_static_arr = sample_frames_uniform(np.stack(static_lm_list, axis=0), LANDMARK_FRAMES)
        lm_seq = self.mp_ext.build_sequence_features(lm_static_arr)
        x_lm = torch.from_numpy(lm_seq).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if self.backend == "hybrid" and "landmark" in self.models:
                rgb_m = self.models.get("improved_rgb") or self.models.get("baseline")
                p_rgb = F.softmax(rgb_m(x_rgb), dim=1)[0]
                p_lm = F.softmax(self.models["landmark"](x_lm), dim=1)[0]
                # Check hand detection ratio: if hands were clearly seen, boost landmark weight
                hand_ratio = float(np.mean((lm_static_arr[:, 286] + lm_static_arr[:, 287]) > 0.5))
                w_lm = (1.0 - rgb_weight) if hand_ratio >= 0.35 else 0.25
                probs = (1.0 - w_lm) * p_rgb + w_lm * p_lm
            elif self.backend == "landmark" and "landmark" in self.models:
                probs = F.softmax(self.models["landmark"](x_lm), dim=1)[0]
            elif self.backend == "improved_rgb" and "improved_rgb" in self.models:
                probs = F.softmax(self.models["improved_rgb"](x_rgb), dim=1)[0]
            else:
                probs = F.softmax(self.models["baseline"](x_rgb), dim=1)[0]

        probs_cpu = probs.cpu()
        top_p, top_i = torch.topk(probs_cpu, k=3)
        top3 = [(self.idx_to_label[i.item()], p.item() * 100.0) for p, i in zip(top_p, top_i)]
        return probs_cpu, top3


def draw_landmarks_on_bgr(frame_bgr, pose, hands):
    h, w = frame_bgr.shape[:2]
    if pose is not None and len(pose) >= 17:
        for a, b in POSE_CONNECTIONS:
            pa, pb = pose[a], pose[b]
            cv2.line(
                frame_bgr,
                (int(pa.x * w), int(pa.y * h)),
                (int(pb.x * w), int(pb.y * h)),
                (255, 200, 60),
                2,
            )
        for idx in (0, 11, 12, 13, 14, 15, 16):
            p = pose[idx]
            cv2.circle(frame_bgr, (int(p.x * w), int(p.y * h)), 4, (0, 230, 255), -1)

    for h_lms in hands:
        for a, b in HAND_CONNECTIONS:
            pa, pb = h_lms[a], h_lms[b]
            cv2.line(
                frame_bgr,
                (int(pa.x * w), int(pa.y * h)),
                (int(pb.x * w), int(pb.y * h)),
                (80, 255, 140),
                2,
            )
        for p in h_lms:
            cv2.circle(frame_bgr, (int(p.x * w), int(p.y * h)), 3, (255, 255, 255), -1)


def render_ui(
    frame_bgr,
    vis_box,
    rgb_224_inset,
    top3,
    status_line,
    backend_name,
    mirror_view,
    flip_input,
    hands_active,
    font_lg,
    font_sm,
):
    x0, y0, x1, y1 = vis_box
    box_color = (60, 255, 130) if hands_active else (180, 180, 180)
    cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), box_color, 2)

    # Draw small 96x96 inset of Pose-Aligned 224x224 crop at top-right
    h, w = frame_bgr.shape[:2]
    inset_sz = 96
    if rgb_224_inset is not None and w > 300 and h > 250:
        inset_bgr = cv2.cvtColor(
            cv2.resize(rgb_224_inset, (inset_sz, inset_sz)), cv2.COLOR_RGB2BGR
        )
        ix0, iy0 = w - inset_sz - 12, 138
        frame_bgr[iy0 : iy0 + inset_sz, ix0 : ix0 + inset_sz] = inset_bgr
        cv2.rectangle(
            frame_bgr, (ix0, iy0), (ix0 + inset_sz, iy0 + inset_sz), (255, 220, 100), 1
        )

    if mirror_view:
        # Mirror only the visual camera image before drawing readable text!
        # Adjust inset if needed — actually drawing text AFTER mirroring keeps text readable!
        frame_bgr = cv2.flip(frame_bgr, 1)

    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil, "RGBA")

    draw.rectangle([(0, 0), (img_pil.width, 132)], fill=(12, 18, 28, 205))
    flags = f"Model: {backend_name.upper()}  |  Gương(M): {'Bật' if mirror_view else 'Tắt'}  |  Đảo tay(F): {'Bật' if flip_input else 'Tắt'}"
    draw.text((16, 8), f"{status_line}   [{flags}]", font=font_sm, fill=(170, 220, 255))

    if top3:
        best_lbl, best_conf = top3[0]
        if best_conf < 22.0:
            draw.text(
                (16, 38),
                f"Chưa rõ động tác (gần nhất: {best_lbl} {best_conf:.1f}%)",
                font=font_lg,
                fill=(255, 195, 90),
            )
        else:
            color = (75, 255, 145) if best_conf >= 45.0 else (255, 220, 95)
            draw.text(
                (16, 38),
                f"Kết quả: {best_lbl}  ({best_conf:.1f}%)",
                font=font_lg,
                fill=color,
            )
        others = "   |   ".join([f"{lbl}: {p:.1f}%" for lbl, p in top3[1:]])
        draw.text((16, 84), f"Top 2-3: {others}", font=font_sm, fill=(215, 215, 215))
    else:
        draw.text(
            (16, 44),
            "Đang chờ bạn đưa tay lên thực hiện ký hiệu...",
            font=font_lg,
            fill=(220, 225, 235),
        )

    draw.rectangle([(0, h - 36), (img_pil.width, h)], fill=(12, 18, 28, 205))
    draw.text(
        (14, h - 29),
        "[A] Tự động theo tay | [SPACE] Đếm ngược 2s | [R] Liên tục | [1-4] Đổi model | [M] Gương | [F] Đảo tay | [Q] Thoát",
        font=font_sm,
        fill=(225, 225, 225),
    )
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def run_video_test(engine, video_path):
    frames = read_clean_video_frames(video_path, denoise=True)
    static_lms = []
    rgb_crops = []
    engine.framer.reset()
    for fr in frames:
        pose, hands, handed = engine.mp_ext.detect_raw(fr)
        feat, _ = engine.mp_ext.encode_single_frame(pose, hands, handed)
        crop224, _ = engine.framer.crop_224(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), pose)
        static_lms.append(feat)
        rgb_crops.append(crop224)
    _, top3 = engine.predict_from_buffers(rgb_crops, static_lms)
    return top3


def open_working_camera(index=0):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for api in backends:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(5):
            ok, fr = cap.read()
            if ok and fr is not None and fr.size > 0:
                return cap
            time.sleep(0.05)
        cap.release()
    return None


def run_webcam():
    engine = SignPredictorEngine()
    print(
        f"Loaded backends: {list(engine.models.keys())} | Active: {engine.backend} | Device: {engine.device}"
    )

    cap = open_working_camera(0)
    if cap is None:
        engine.close()
        raise RuntimeError("Không mở được hoặc không đọc được khung hình từ camera laptop.")

    font_lg = load_font(26)
    font_sm = load_font(15)

    mode = "auto"  # "auto", "countdown", "recording", "locked", "realtime"
    mirror_view = True
    flip_input = False
    show_skeleton = True

    sample_interval = 0.095  # ~2.3s for 24 frames (matches 2.41s median dataset duration!)
    last_sample_t = 0.0

    # Pre-roll buffer for Auto-Gesture trigger so initial hand rise is included
    preroll_rgb = deque(maxlen=4)
    preroll_lm = deque(maxlen=4)

    rec_rgb = []
    rec_lm = []
    auto_recording = False
    inactive_streak = 0

    rt_rgb = deque(maxlen=LANDMARK_FRAMES)
    rt_lm = deque(maxlen=LANDMARK_FRAMES)
    rt_ema_probs = None
    rt_step = 0

    countdown_start = 0.0
    countdown_sec = 2.0
    top3 = []

    print("Camera đã sẵn sàng! Chế độ mặc định: TỰ ĐỘNG THEO TAY [A]. Nhấn Q để thoát.")
    failed_reads = 0
    try:
        while True:
            ret, raw_bgr = cap.read()
            if not ret or raw_bgr is None:
                failed_reads += 1
                if failed_reads > 15:
                    break
                time.sleep(0.02)
                continue
            failed_reads = 0

            proc_bgr = cv2.flip(raw_bgr, 1) if flip_input else raw_bgr.copy()
            proc_rgb = maybe_denoise_rgb(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))

            pose, hands, handed = engine.mp_ext.detect_raw(proc_rgb)
            lm_feat, hands_active = engine.mp_ext.encode_single_frame(pose, hands, handed)
            rgb_224, vis_box = engine.framer.crop_224(proc_bgr, pose)

            now = time.time()
            sampled_tick = (now - last_sample_t) >= sample_interval
            if sampled_tick:
                last_sample_t = now

            if mode == "auto":
                if not auto_recording:
                    if sampled_tick:
                        preroll_rgb.append(rgb_224)
                        preroll_lm.append(lm_feat)
                    if hands_active:
                        auto_recording = True
                        inactive_streak = 0
                        rec_rgb = list(preroll_rgb) + [rgb_224]
                        rec_lm = list(preroll_lm) + [lm_feat]
                    status = "TỰ ĐỘNG: Đưa tay lên để bắt đầu ghi ký hiệu"
                else:
                    if sampled_tick:
                        rec_rgb.append(rgb_224)
                        rec_lm.append(lm_feat)
                        if not hands_active:
                            inactive_streak += 1
                        else:
                            inactive_streak = 0

                    status = f"TỰ ĐỘNG: Đang ghi cử chỉ... ({len(rec_rgb)}/28 frames)"
                    # Finish when hands return to rest (after >= 10 frames) or max 28 frames (~2.6s)
                    if (len(rec_rgb) >= 11 and inactive_streak >= 3) or len(rec_rgb) >= 28:
                        if len(rec_rgb) >= 8:
                            _, top3 = engine.predict_from_buffers(rec_rgb, rec_lm)
                        auto_recording = False
                        preroll_rgb.clear()
                        preroll_lm.clear()

            elif mode == "countdown":
                rem = countdown_sec - (now - countdown_start)
                if rem > 0:
                    status = f"Chuẩn bị tư thế... Bắt đầu ghi sau {rem:.1f}s"
                else:
                    rec_rgb, rec_lm = [], []
                    mode = "recording"
                    status = "Đang ghi cử chỉ... 0/24"

            elif mode == "recording":
                if sampled_tick:
                    rec_rgb.append(rgb_224)
                    rec_lm.append(lm_feat)
                status = f"Đang ghi cử chỉ... {len(rec_rgb)}/{LANDMARK_FRAMES}"
                if len(rec_rgb) >= LANDMARK_FRAMES:
                    _, top3 = engine.predict_from_buffers(rec_rgb, rec_lm)
                    mode = "locked"

            elif mode == "locked":
                status = "Đã khóa kết quả (SPACE: ghi lại | A: tự động | R: liên tục)"

            else:  # realtime
                if sampled_tick:
                    rt_rgb.append(rgb_224)
                    rt_lm.append(lm_feat)
                    rt_step += 1
                    if len(rt_rgb) >= 14 and rt_step % 3 == 0:
                        if hands_active:
                            probs, _ = engine.predict_from_buffers(list(rt_rgb), list(rt_lm))
                            rt_ema_probs = (
                                probs
                                if rt_ema_probs is None
                                else 0.55 * probs + 0.45 * rt_ema_probs
                            )
                            tp, ti = torch.topk(rt_ema_probs, k=3)
                            top3 = [
                                (engine.idx_to_label[i.item()], p.item() * 100.0)
                                for p, i in zip(tp, ti)
                            ]
                        else:
                            rt_ema_probs = None
                            top3 = []
                status = f"LIÊN TỤC ({len(rt_rgb)}/{LANDMARK_FRAMES} frames)"

            disp_bgr = proc_bgr.copy()
            if show_skeleton:
                draw_landmarks_on_bgr(disp_bgr, pose, hands)

            ui_frame = render_ui(
                disp_bgr,
                vis_box,
                rgb_224,
                top3,
                status,
                engine.backend,
                mirror_view,
                flip_input,
                hands_active,
                font_lg,
                font_sm,
            )
            cv2.imshow("Vietnamese Sign Language Recognition (Hybrid AI)", ui_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                countdown_start = time.time()
                auto_recording = False
                mode = "countdown"
            elif key in (ord("a"), ord("A")):
                auto_recording = False
                preroll_rgb.clear()
                preroll_lm.clear()
                mode = "auto"
            elif key in (ord("r"), ord("R")):
                rt_rgb.clear()
                rt_lm.clear()
                rt_ema_probs = None
                mode = "realtime"
            elif key in (ord("m"), ord("M")):
                mirror_view = not mirror_view
            elif key in (ord("f"), ord("F")):
                flip_input = not flip_input
                engine.framer.reset()
            elif key in (ord("s"), ord("S")):
                show_skeleton = not show_skeleton
            elif key == ord("1"):
                engine.set_backend("hybrid")
            elif key == ord("2"):
                engine.set_backend("landmark")
            elif key == ord("3"):
                engine.set_backend("improved_rgb")
            elif key == ord("4"):
                engine.set_backend("baseline")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        engine.close()


def main():
    parser = argparse.ArgumentParser(description="Vietnamese Sign Language Camera & Video Demo")
    parser.add_argument("--video", type=str, default=None, help="Test prediction on a video file")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test on sample dataset videos")
    args = parser.parse_args()

    if args.self_test:
        engine = SignPredictorEngine()
        print(f"Self-test | Backends: {list(engine.models.keys())} | Active: {engine.backend}")
        folders = sorted(os.listdir("dataset/train"))[:5]
        for folder in folders:
            p = os.path.join("dataset/train", folder)
            if not os.path.isdir(p):
                continue
            vid = os.path.join(p, sorted(os.listdir(p))[0])
            top3 = run_video_test(engine, vid)
            print(f"  GT={folder} -> Top1={top3[0][0]} ({top3[0][1]:.1f}%) | Top3={top3}")
        engine.close()
        return

    if args.video:
        engine = SignPredictorEngine()
        top3 = run_video_test(engine, args.video)
        print(f"Video: {args.video} (backend={engine.backend})")
        for rank, (lbl, conf) in enumerate(top3, 1):
            print(f"  #{rank}: {lbl} ({conf:.2f}%)")
        engine.close()
        return

    run_webcam()


if __name__ == "__main__":
    main()
