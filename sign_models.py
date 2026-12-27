import os
import pickle
import unicodedata
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

NUM_CLASSES = 100
RGB_FRAMES = 16
LANDMARK_FRAMES = 24
INPUT_SIZE = 224

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

UPPER_POSE_IDXS = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
LANDMARK_STATIC_DIM = 288
LANDMARK_INPUT_DIM = 573  # 288 static + 285 velocity


def load_label_mapping(label_to_idx_path="dataset/label_mapping.pkl"):
    with open(label_to_idx_path, "rb") as f:
        raw = pickle.load(f)
    label_to_idx = {unicodedata.normalize("NFC", k): v for k, v in raw.items()}
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    return label_to_idx, idx_to_label


def maybe_denoise_rgb(frame_rgb):
    """Clean salt-and-pepper noise when high-frequency impulse spikes are detected."""
    med = cv2.medianBlur(frame_rgb, 3)
    diff = np.abs(frame_rgb.astype(np.int16) - med.astype(np.int16))
    spike_ratio = np.mean(diff > 55)
    if spike_ratio > 0.035:
        return med
    return frame_rgb


def read_clean_video_frames(video_path, denoise=True):
    """Read video frames in RGB, dropping corrupted solid-color frames (std < 3.0)."""
    cap = cv2.VideoCapture(video_path)
    raw_frames = []
    valid_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        raw_frames.append(rgb)
        if rgb.std() >= 3.0:
            if denoise:
                rgb = maybe_denoise_rgb(rgb)
            valid_frames.append(rgb)
    cap.release()

    frames = valid_frames if len(valid_frames) >= 4 else raw_frames
    if len(frames) == 0:
        raise ValueError(f"Could not read any frames from {video_path}")
    return np.stack(frames, axis=0)


def sample_frames_uniform(frames_np, target_frames):
    n = frames_np.shape[0]
    if n == target_frames:
        return frames_np
    elif n < target_frames:
        pad = np.repeat(frames_np[-1:], target_frames - n, axis=0)
        return np.concatenate([frames_np, pad], axis=0)
    else:
        idx = np.linspace(0, n - 1, target_frames).round().astype(int)
        idx = np.clip(idx, 0, n - 1)
        return frames_np[idx]


def frames_to_rgb_tensor(frames_np, size=INPUT_SIZE):
    if frames_np.shape[1] != size or frames_np.shape[2] != size:
        frames_np = np.stack(
            [cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in frames_np],
            axis=0,
        )
    t = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
    return (t - IMAGENET_MEAN) / IMAGENET_STD


# =====================================================================
# Pose-Aligned Framing for Live Webcam -> Matches Dataset Proportions
# =====================================================================
class PoseAlignedFramer:
    """
    Matches live webcam framing to dataset/train statistics:
      median nose_y = 0.338, shoulder_y = 0.532, shoulder_w = 0.340
    Uses EMA smoothing so the crop window stays steady during hand movement.
    """

    def __init__(self, ema_alpha=0.18):
        self.ema_alpha = ema_alpha
        self.box = None  # (cx, cy, half_w, half_h) in pixel coordinates

    def reset(self):
        self.box = None

    def crop_224(self, frame_bgr, pose_landmarks=None):
        h, w = frame_bgr.shape[:2]
        target_box = None

        if pose_landmarks is not None and len(pose_landmarks) >= 13:
            nose = pose_landmarks[0]
            l_sh = pose_landmarks[11]
            r_sh = pose_landmarks[12]
            sh_cx = 0.5 * (l_sh.x + r_sh.x) * w
            sh_cy = 0.5 * (l_sh.y + r_sh.y) * h
            sh_w_px = abs(l_sh.x - r_sh.x) * w
            dy_px = max((0.5 * (l_sh.y + r_sh.y) - nose.y) * h, 18.0)

            if sh_w_px > 25.0:
                # Dataset has shoulder_w ~= 0.34 of width, shoulder_y ~= 0.53 of height,
                # and (shoulder_y - nose_y) ~= 0.194 of height.
                crop_w = max(sh_w_px / 0.34, dy_px * 1.78 / 0.34)
                crop_h = max(dy_px / 0.194, crop_w * 0.78)
                # Place sh_cy at 0.532 of crop_h -> center of crop is sh_cy + (0.5 - 0.532)*crop_h
                cx = sh_cx
                cy = sh_cy - 0.032 * crop_h
                target_box = np.array([cx, cy, 0.5 * crop_w, 0.5 * crop_h], dtype=np.float32)

        if target_box is not None:
            if self.box is None:
                self.box = target_box
            else:
                self.box = (1.0 - self.ema_alpha) * self.box + self.ema_alpha * target_box

        if self.box is None:
            # Fallback: 4:3 center crop (closer to dataset aspect ratio than 1:1)
            crop_h = float(h)
            crop_w = min(float(w), crop_h * 1.25)
            cx, cy = 0.5 * w, 0.5 * h
            hw, hh = 0.5 * crop_w, 0.5 * crop_h
        else:
            cx, cy, hw, hh = self.box

        x0, x1 = int(round(cx - hw)), int(round(cx + hw))
        y0, y1 = int(round(cy - hh)), int(round(cy + hh))

        # Pad with border replication if virtual box extends outside camera frame
        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - w)
        pad_b = max(0, y1 - h)

        if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
            padded = cv2.copyMakeBorder(
                frame_bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE
            )
            crop = padded[y0 + pad_t : y1 + pad_t, x0 + pad_l : x1 + pad_l]
        else:
            crop = frame_bgr[y0:y1, x0:x1]

        if crop.size == 0:
            crop = frame_bgr

        resized_bgr = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        rgb_224 = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        vis_box = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
        return rgb_224, vis_box


# =====================================================================
# MediaPipe Background- & Scale-Invariant Landmark Extractor
# =====================================================================
class MediaPipeExtractor:
    def __init__(
        self,
        pose_task_path="assets/pose_landmarker_lite.task",
        hand_task_path="assets/hand_landmarker.task",
    ):
        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pose_task_path),
            num_poses=1,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
        )
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_task_path),
            num_hands=2,
            min_hand_detection_confidence=0.30,
            min_hand_presence_confidence=0.30,
        )
        self.pose_lm = mp_vision.PoseLandmarker.create_from_options(pose_opts)
        self.hand_lm = mp_vision.HandLandmarker.create_from_options(hand_opts)

    def close(self):
        self.pose_lm.close()
        self.hand_lm.close()

    def detect_raw(self, frame_rgb):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        pr = self.pose_lm.detect(mp_img)
        hr = self.hand_lm.detect(mp_img)
        pose = pr.pose_landmarks[0] if pr.pose_landmarks else None
        hands = hr.hand_landmarks if hr.hand_landmarks else []
        handedness = hr.handedness if hr.handedness else []
        return pose, hands, handedness

    @staticmethod
    def encode_single_frame(pose, hands, handedness):
        """
        Encode 1 frame into 288 static scale- & aspect-ratio-invariant features.
        Also returns `hands_active` (bool: wrist raised or hand detected in signing zone).
        """
        feat = np.zeros(LANDMARK_STATIC_DIM, dtype=np.float32)
        pose_ok = 1.0 if (pose is not None and len(pose) >= 17) else 0.0

        if pose_ok:
            nose = pose[0]
            l_sh, r_sh = pose[11], pose[12]
            cx = 0.5 * (l_sh.x + r_sh.x)
            cy = 0.5 * (l_sh.y + r_sh.y)
            scale_x = max(abs(l_sh.x - r_sh.x), 0.12)
            scale_y = max(abs(cy - nose.y), 0.08)
        else:
            cx, cy, scale_x, scale_y = 0.5, 0.53, 0.34, 0.19

        def norm_xy(pt_x, pt_y):
            return (
                np.clip((pt_x - cx) / scale_x, -4.0, 4.0),
                np.clip((pt_y - cy) / scale_y, -4.0, 4.0),
            )

        # 1. Upper-body pose: 13 * 2 = 26 (indices 0..26)
        anchors = {}
        if pose_ok:
            for i, pidx in enumerate(UPPER_POSE_IDXS):
                nx, ny = norm_xy(pose[pidx].x, pose[pidx].y)
                feat[2 * i] = nx
                feat[2 * i + 1] = ny
            anchors["nose"] = norm_xy(pose[0].x, pose[0].y)
            anchors["mouth"] = norm_xy(
                0.5 * (pose[9].x + pose[10].x), 0.5 * (pose[9].y + pose[10].y)
            )
            anchors["l_ear"] = norm_xy(pose[7].x, pose[7].y)
            anchors["r_ear"] = norm_xy(pose[8].x, pose[8].y)
            anchors["chest"] = (0.0, 0.0)
        else:
            anchors["nose"] = (0.0, -1.0)
            anchors["mouth"] = (0.0, -0.65)
            anchors["l_ear"] = (0.35, -1.0)
            anchors["r_ear"] = (-0.35, -1.0)
            anchors["chest"] = (0.0, 0.0)

        # Assign detected hands to Left (slot 0) and Right (slot 1)
        slots = [None, None]
        if hands:
            if pose_ok and len(hands) <= 2:
                lw_x, lw_y = pose[15].x, pose[15].y
                rw_x, rw_y = pose[16].x, pose[16].y
                used = set()
                # Match by closest pose wrist first
                cand_pairs = []
                for hi, h_lms in enumerate(hands):
                    wx, wy = h_lms[0].x, h_lms[0].y
                    dl = (wx - lw_x) ** 2 + (wy - lw_y) ** 2
                    dr = (wx - rw_x) ** 2 + (wy - rw_y) ** 2
                    cand_pairs.append((dl, hi, 0))
                    cand_pairs.append((dr, hi, 1))
                cand_pairs.sort(key=lambda t: t[0])
                used_slots = set()
                for _, hi, s in cand_pairs:
                    if hi not in used and s not in used_slots:
                        slots[s] = hands[hi]
                        used.add(hi)
                        used_slots.add(s)
            else:
                for hi, h_lms in enumerate(hands[:2]):
                    label = ""
                    if hi < len(handedness) and handedness[hi]:
                        label = handedness[hi][0].category_name
                    s = 0 if label == "Left" else 1
                    if slots[s] is not None:
                        s = 1 - s
                    slots[s] = h_lms

        # 2. Encode each hand: 105 dims each -> Left: 26..131, Right: 131..236
        hand_norm_pts = [None, None]
        for s in range(2):
            h_lms = slots[s]
            if h_lms is None:
                continue
            base = 26 + s * 105
            g_pts = np.zeros((21, 2), dtype=np.float32)
            raw_xyz = np.zeros((21, 3), dtype=np.float32)
            for k in range(21):
                gx, gy = norm_xy(h_lms[k].x, h_lms[k].y)
                g_pts[k, 0] = gx
                g_pts[k, 1] = gy
                raw_xyz[k, 0] = h_lms[k].x
                raw_xyz[k, 1] = h_lms[k].y
                raw_xyz[k, 2] = h_lms[k].z
            hand_norm_pts[s] = g_pts
            feat[base : base + 42] = g_pts.reshape(-1)

            # Local wrist-centered shape normalized by palm size (wrist 0 to middle_mcp 9)
            wrist = raw_xyz[0:1]
            palm_len = max(float(np.linalg.norm(raw_xyz[9, :2] - raw_xyz[0, :2])), 0.02)
            local_shape = np.clip((raw_xyz - wrist) / palm_len, -3.5, 3.5)
            feat[base + 42 : base + 105] = local_shape.reshape(-1)

        # 3. Semantic hand-to-face/chest vectors: 236..276 (40 dims)
        anchor_list = [
            anchors["nose"],
            anchors["mouth"],
            anchors["l_ear"],
            anchors["r_ear"],
            anchors["chest"],
        ]
        offset = 236
        for s in range(2):
            g_pts = hand_norm_pts[s]
            if g_pts is not None:
                for pt_idx in (0, 8):  # wrist and index fingertip
                    px, py = g_pts[pt_idx, 0], g_pts[pt_idx, 1]
                    for ax, ay in anchor_list:
                        feat[offset] = np.clip(px - ax, -4.0, 4.0)
                        feat[offset + 1] = np.clip(py - ay, -4.0, 4.0)
                        offset += 2
            else:
                offset += 20

        # 4. Two-hand interaction vectors (wrist 0, thumb_tip 4, index_tip 8): 276..285 (9 dims)
        if hand_norm_pts[0] is not None and hand_norm_pts[1] is not None:
            for k_i, pt_idx in enumerate((0, 4, 8)):
                dx = np.clip(hand_norm_pts[0][pt_idx, 0] - hand_norm_pts[1][pt_idx, 0], -4.0, 4.0)
                dy = np.clip(hand_norm_pts[0][pt_idx, 1] - hand_norm_pts[1][pt_idx, 1], -4.0, 4.0)
                dist = min(float(np.hypot(dx, dy)), 5.0)
                feat[276 + 3 * k_i] = dx
                feat[276 + 3 * k_i + 1] = dy
                feat[276 + 3 * k_i + 2] = dist

        # 5. Presence flags: 285..288 (3 dims)
        l_ok = 1.0 if slots[0] is not None else 0.0
        r_ok = 1.0 if slots[1] is not None else 0.0
        feat[285] = pose_ok
        feat[286] = l_ok
        feat[287] = r_ok

        # Check if hands are actively raised into signing space (wrist higher than rest level)
        hands_active = False
        if pose_ok:
            # In normalized coords, mid-shoulder is y=0, nose is y=-1, stomach rest is y ~ +1.8..+2.3
            lw_ny = feat[2 * 11 + 1]  # index 11 in UPPER_POSE_IDXS is pose[15] (left wrist)
            rw_ny = feat[2 * 12 + 1]  # index 12 in UPPER_POSE_IDXS is pose[16] (right wrist)
            if lw_ny < 1.55 or rw_ny < 1.55:
                hands_active = True
        if l_ok or r_ok:
            for s in range(2):
                if hand_norm_pts[s] is not None and hand_norm_pts[s][0, 1] < 1.65:
                    hands_active = True

        return feat, hands_active

    @staticmethod
    def build_sequence_features(static_seq):
        """
        Given (T, 288) static features:
          1) Interpolate short 1-2 frame dropouts for each hand slot to combat motion blur.
          2) Append frame-to-frame velocity of spatial dims (0..285) -> (T, 573).
        """
        seq = static_seq.copy()
        T = seq.shape[0]

        # Interpolate 1-2 frame gaps for left hand (26..131, flag 286) and right hand (131..236, flag 287)
        for sl, flag_idx in [(slice(26, 131), 286), (slice(131, 236), 287)]:
            present = seq[:, flag_idx] > 0.5
            idx_present = np.where(present)[0]
            if len(idx_present) >= 2:
                for i in range(len(idx_present) - 1):
                    a, b = idx_present[i], idx_present[i + 1]
                    if 1 < (b - a) <= 3:
                        for t in range(a + 1, b):
                            w = (t - a) / float(b - a)
                            seq[t, sl] = (1.0 - w) * seq[a, sl] + w * seq[b, sl]

        vel = np.zeros((T, 285), dtype=np.float32)
        vel[1:] = seq[1:, :285] - seq[:-1, :285]
        return np.concatenate([seq, vel], axis=1)

    def extract_video(self, frames_np, target_frames=LANDMARK_FRAMES):
        sampled = sample_frames_uniform(frames_np, target_frames)
        static_list = []
        for fr in sampled:
            pose, hands, handedness = self.detect_raw(fr)
            feat, _ = self.encode_single_frame(pose, hands, handedness)
            static_list.append(feat)
        static_seq = np.stack(static_list, axis=0)
        return self.build_sequence_features(static_seq)


# =====================================================================
# Model Architectures
# =====================================================================
class BaselineCRNN(nn.Module):
    """Exact match for baseline.ipynb (best_model.pth & final/best_model.pth)."""

    def __init__(self, num_classes=NUM_CLASSES, hidden_size=256):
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
        return self.fc(rnn_out[:, -1, :])


class TemporalAttentionPool(nn.Module):
    """Learns to weight peak signing frames higher than start/end rest frames."""

    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, seq):
        # seq: (B, T, D)
        scores = self.attn(seq)  # (B, T, 1)
        weights = F.softmax(scores, dim=1)
        attn_pooled = torch.sum(seq * weights, dim=1)
        max_pooled, _ = seq.max(dim=1)
        return torch.cat([attn_pooled, max_pooled], dim=-1)


class ImprovedRGBNet(nn.Module):
    """
    Upgraded RGB Video Classifier:
      - ResNet-18 backbone + Feature Dropout
      - 2-layer Bidirectional LSTM (actual recurrent dropout active!)
      - Temporal Attention + Max Pooling across all 16 frames (invariant to start/end timing)
      - LayerNorm + Dropout classifier head
    """

    def __init__(self, num_classes=NUM_CLASSES, hidden_size=256, pretrained=False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet18(weights=weights)
        self.cnn = nn.Sequential(*list(resnet.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feat_drop = nn.Dropout(0.30)
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.30,
        )
        rnn_dim = hidden_size * 2
        self.temporal_pool = TemporalAttentionPool(rnn_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(rnn_dim * 2),
            nn.Dropout(0.40),
            nn.Linear(rnn_dim * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        B, T, C, H, W = x.size()
        x = x.view(B * T, C, H, W)
        features = self.pool(self.cnn(x)).squeeze(-1).squeeze(-1)
        seq = self.feat_drop(features.view(B, T, 512))
        rnn_out, _ = self.rnn(seq)
        pooled = self.temporal_pool(rnn_out)
        return self.head(pooled)


class LandmarkBiLSTM(nn.Module):
    """
    Background-, Lighting-, Clothing-, and Distance-Invariant Spatiotemporal Classifier
    operating on normalized MediaPipe Hand + Upper-Body Pose trajectories (T, 573).
    """

    def __init__(self, input_dim=LANDMARK_INPUT_DIM, hidden_size=256, num_classes=NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        # Local temporal conv block (kernel=3) with residual connection
        self.tconv = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size),
        )
        self.rnn = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.30,
        )
        rnn_dim = hidden_size * 2
        self.temporal_pool = TemporalAttentionPool(rnn_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(rnn_dim * 2),
            nn.Dropout(0.35),
            nn.Linear(rnn_dim * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        # x: (B, T, input_dim)
        h = self.stem(x)  # (B, T, H)
        h_conv = self.tconv(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(h + h_conv)
        rnn_out, _ = self.rnn(h)
        pooled = self.temporal_pool(rnn_out)
        return self.head(pooled)
