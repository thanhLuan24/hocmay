import concurrent.futures
import json
import os
import pickle
import queue
import random
import threading
import time
import unicodedata

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.optim import AdamW
from tqdm import tqdm

from sign_models import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    LANDMARK_FRAMES,
    NUM_CLASSES,
    RGB_FRAMES,
    ImprovedRGBNet,
    MediaPipeExtractor,
    load_label_mapping,
    read_clean_video_frames,
    sample_frames_uniform,
)

JPEG_CACHE_PATH = r"C:\Users\probu\.gemini\antigravity\brain\02f9ba14-b489-4a1f-bb17-6965ac35794c\scratch\frames_jpeg_cache.pkl"
LANDMARK_CACHE_PATH = "final/landmarks_cache.npz"

_TLS = threading.local()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_or_load_stratified_split(
    root_dir="dataset/train",
    label_to_idx_path="dataset/label_mapping.pkl",
    split_json_path="final/split_indices.json",
    val_ratio=0.15,
    seed=42,
):
    os.makedirs(os.path.dirname(split_json_path), exist_ok=True)
    label_to_idx, _ = load_label_mapping(label_to_idx_path)

    if os.path.exists(split_json_path):
        with open(split_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if os.path.exists(data["train"][0]["path"]):
            return data["train"], data["val"]

    train_items, val_items = [], []
    folders = sorted(
        os.listdir(root_dir), key=lambda s: unicodedata.normalize("NFC", s)
    )[:NUM_CLASSES]

    for folder in folders:
        folder_path = os.path.join(root_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        norm_label = unicodedata.normalize("NFC", folder)
        label_idx = int(label_to_idx[norm_label])
        vids = sorted(os.listdir(folder_path))
        items = [
            {
                "path": os.path.join(folder_path, v).replace("\\", "/"),
                "label": norm_label,
                "label_idx": label_idx,
            }
            for v in vids
            if v.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        ]
        rng = np.random.RandomState(seed + label_idx)
        perm = rng.permutation(len(items))
        n_val = max(1, int(round(len(items) * val_ratio)))
        val_set = set(perm[:n_val].tolist())
        for i, it in enumerate(items):
            if i in val_set:
                val_items.append(it)
            else:
                train_items.append(it)

    with open(split_json_path, "w", encoding="utf-8") as f:
        json.dump({"train": train_items, "val": val_items}, f, ensure_ascii=False, indent=2)
    return train_items, val_items


def _get_mp_ext():
    if not hasattr(_TLS, "ext"):
        _TLS.ext = MediaPipeExtractor()
    return _TLS.ext


def build_unified_caches(all_items, num_consumers=6):
    """
    Single sequential disk-read pass over dataset/train (eliminating random disk seek thrashing!)
    that simultaneously builds:
      1) In-memory JPEG-compressed 24-frame cache (~770 MB) for ultra-fast GPU RGB training
      2) MediaPipe Pose + Hand 24-frame static landmark cache (~25 MB) for Step 4
    """
    need_jpeg = not os.path.exists(JPEG_CACHE_PATH)
    need_lm = not os.path.exists(LANDMARK_CACHE_PATH)

    if not need_jpeg and not need_lm:
        print(f"Loading prebuilt RAM JPEG cache from {JPEG_CACHE_PATH}...")
        with open(JPEG_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    unique_paths = sorted({it["path"] for it in all_items})
    print(
        f"Building unified sequential cache for {len(unique_paths)} videos "
        f"(JPEG={need_jpeg}, Landmarks={need_lm})..."
    )

    q = queue.Queue(maxsize=48)
    jpeg_dict = {}
    lm_dict = {}
    lock = threading.Lock()
    pbar = tqdm(total=len(unique_paths), desc="Sequential Read + MP Extract")

    def consumer():
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        ext = _get_mp_ext() if need_lm else None
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                break
            vp, sampled_rgb = item
            jpegs = None
            if need_jpeg:
                jpegs = []
                for fr in sampled_rgb:
                    _, buf = cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), encode_param)
                    jpegs.append(buf.tobytes())

            st_feat = None
            if need_lm:
                st_list = []
                for fr in sampled_rgb:
                    pose, hands, handed = ext.detect_raw(fr)
                    feat, _ = ext.encode_single_frame(pose, hands, handed)
                    st_list.append(feat)
                st_feat = np.stack(st_list, axis=0).astype(np.float32)

            with lock:
                if jpegs is not None:
                    jpeg_dict[vp] = jpegs
                if st_feat is not None:
                    lm_dict[vp] = st_feat
                pbar.update(1)
            q.task_done()

    threads = [threading.Thread(target=consumer, daemon=True) for _ in range(num_consumers)]
    for t in threads:
        t.start()

    # Single sequential reader thread -> max sequential disk throughput!
    for vp in unique_paths:
        frames = read_clean_video_frames(vp, denoise=True)
        sampled = sample_frames_uniform(frames, LANDMARK_FRAMES)  # 24 clean frames
        q.put((vp, sampled))

    for _ in range(num_consumers):
        q.put(None)
    for t in threads:
        t.join()
    pbar.close()

    if need_lm:
        os.makedirs(os.path.dirname(LANDMARK_CACHE_PATH), exist_ok=True)
        ordered_paths = np.array(unique_paths, dtype=object)
        ordered_feats = np.stack([lm_dict[p] for p in unique_paths], axis=0)
        np.savez_compressed(LANDMARK_CACHE_PATH, paths=ordered_paths, static_feats=ordered_feats)
        print(f"Saved MediaPipe landmarks cache to {LANDMARK_CACHE_PATH} {ordered_feats.shape}")

    if need_jpeg:
        os.makedirs(os.path.dirname(JPEG_CACHE_PATH), exist_ok=True)
        with open(JPEG_CACHE_PATH, "wb") as f:
            pickle.dump(jpeg_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved RAM JPEG cache to {JPEG_CACHE_PATH} ({len(jpeg_dict)} videos)")
        return jpeg_dict
    else:
        with open(JPEG_CACHE_PATH, "rb") as f:
            return pickle.load(f)


def decode_cached_video(jpeg_list):
    frames = [
        cv2.cvtColor(
            cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR),
            cv2.COLOR_BGR2RGB,
        )
        for b in jpeg_list
    ]
    return np.stack(frames, axis=0)


def augment_video_clip(frames_np, rng):
    n = frames_np.shape[0]
    if n > 10 and rng.rand() < 0.85:
        start = rng.randint(0, max(1, int(0.18 * n) + 1))
        end = rng.randint(min(n, int(0.82 * n)), n + 1)
        if end - start >= 8:
            frames_np = frames_np[start:end]

    n2 = frames_np.shape[0]
    if n2 >= RGB_FRAMES:
        base_idx = np.linspace(0, n2 - 1, RGB_FRAMES)
        jitter = rng.uniform(-0.45, 0.45, size=RGB_FRAMES)
        idx = np.clip(np.round(base_idx + jitter).astype(int), 0, n2 - 1)
        idx.sort()
        clip = frames_np[idx]
    else:
        clip = sample_frames_uniform(frames_np, RGB_FRAMES)

    _, h, w, _ = clip.shape
    if rng.rand() < 0.90:
        scale = rng.uniform(0.68, 1.22)
        aspect = rng.uniform(0.84, 1.20)
        win_h = int(round(h * scale))
        win_w = int(round(w * scale * aspect))
        shift_y = int(round(rng.uniform(-0.12, 0.12) * h))
        shift_x = int(round(rng.uniform(-0.12, 0.12) * w))
        cy, cx = h // 2 + shift_y, w // 2 + shift_x
        y0, y1 = cy - win_h // 2, cy - win_h // 2 + win_h
        x0, x1 = cx - win_w // 2, cx - win_w // 2 + win_w

        pad_t, pad_b = max(0, -y0), max(0, y1 - h)
        pad_l, pad_r = max(0, -x0), max(0, x1 - w)

        out_frames = []
        for fr in clip:
            if pad_t or pad_b or pad_l or pad_r:
                fr_p = cv2.copyMakeBorder(fr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
                crop = fr_p[y0 + pad_t : y1 + pad_t, x0 + pad_l : x1 + pad_l]
            else:
                crop = fr[y0:y1, x0:x1]
            out_frames.append(cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR))
        clip = np.stack(out_frames, axis=0)

    clip_f = clip.astype(np.float32)
    if rng.rand() < 0.85:
        alpha = rng.uniform(0.68, 1.35)
        beta = rng.uniform(-28.0, 28.0)
        wb = rng.uniform(0.84, 1.16, size=(1, 1, 1, 3)).astype(np.float32)
        clip_f = (clip_f - 127.5) * alpha + 127.5 + beta
        clip_f = clip_f * wb

    if rng.rand() < 0.30:
        sigma = rng.uniform(2.0, 8.0)
        noise = rng.normal(0.0, sigma, size=clip_f.shape).astype(np.float32)
        clip_f = clip_f + noise

    return np.clip(clip_f, 0, 255).astype(np.uint8)


def simulate_webcam_shift(frames_np, idx_seed=0):
    rng = np.random.RandomState(1000 + idx_seed)
    n = frames_np.shape[0]
    sub = frames_np[: max(8, int(n * 0.88))]
    clip = sample_frames_uniform(sub, RGB_FRAMES)
    _, h, w, _ = clip.shape
    win = int(h * 0.75)
    y0 = max(0, int(h * 0.06))
    x0 = max(0, min(w - win, (w - win) // 2 + int(rng.uniform(-10, 10))))
    cropped = np.stack(
        [cv2.resize(f[y0 : y0 + win, x0 : x0 + win], (INPUT_SIZE, INPUT_SIZE)) for f in clip],
        axis=0,
    ).astype(np.float32)
    wb = np.array([1.12, 1.00, 0.86], dtype=np.float32).reshape(1, 1, 1, 3)
    return np.clip(cropped * 0.85 * wb + 12.0, 0, 255).astype(np.uint8)


class RGBSignDataset:
    def __init__(self, items, mode="train", jpeg_cache=None):
        self.items = items
        self.mode = mode
        self.jpeg_cache = jpeg_cache

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        if self.jpeg_cache is not None and it["path"] in self.jpeg_cache:
            frames = decode_cached_video(self.jpeg_cache[it["path"]])
        else:
            frames = read_clean_video_frames(it["path"], denoise=True)

        if self.mode == "train":
            clip = augment_video_clip(frames, np.random.RandomState())
        elif self.mode == "webcam_shift":
            clip = simulate_webcam_shift(frames, idx_seed=idx)
        else:
            clip = sample_frames_uniform(frames, RGB_FRAMES)

        if clip.shape[1] != INPUT_SIZE or clip.shape[2] != INPUT_SIZE:
            clip = np.stack([cv2.resize(f, (INPUT_SIZE, INPUT_SIZE)) for f in clip], axis=0)

        t = torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255.0
        t = (t - IMAGENET_MEAN) / IMAGENET_STD
        return {"frames": t, "label_idx": it["label_idx"]}


class ThreadedBatchIter:
    """Fast in-RAM JPEG decode + augmentation across 4 threads (zero disk I/O!)."""

    def __init__(self, dataset, batch_size=32, shuffle=True, max_workers=4):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_workers = max_workers

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        idxs = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(idxs)
        batches = [
            idxs[i : i + self.batch_size] for i in range(0, len(idxs), self.batch_size)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            pending = []
            for b_idxs in batches:
                pending.append(pool.submit(self._load_batch, b_idxs))
                if len(pending) >= 3:
                    yield pending.pop(0).result()
            while pending:
                yield pending.pop(0).result()

    def _load_batch(self, b_idxs):
        items = [self.dataset[i] for i in b_idxs]
        frames = torch.stack([it["frames"] for it in items], dim=0)
        labels = torch.tensor([it["label_idx"] for it in items], dtype=torch.long)
        return {"frames": frames, "label_idx": labels}


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    preds, labels_all = [], []
    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        labels = batch["label_idx"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logits = model(frames)
            loss = criterion(logits, labels)
        total_loss += loss.item()
        preds.extend(logits.argmax(dim=1).cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    p, r, f1, _ = precision_recall_fscore_support(
        labels_all, preds, average="macro", zero_division=0
    )
    acc = accuracy_score(labels_all, preds)
    return total_loss / max(1, len(loader)), {
        "acc": acc * 100.0,
        "f1": f1 * 100.0,
        "precision": p * 100.0,
        "recall": r * 100.0,
    }


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"=== Training ImprovedRGBNet on {device.upper()} ===")

    train_items, val_items = build_or_load_stratified_split()
    print(f"Stratified split -> Train: {len(train_items)} | Unseen Val: {len(val_items)}")

    jpeg_cache = build_unified_caches(train_items + val_items, num_consumers=6)

    train_ds = RGBSignDataset(train_items, mode="train", jpeg_cache=jpeg_cache)
    val_ds = RGBSignDataset(val_items, mode="val", jpeg_cache=jpeg_cache)
    shift_ds = RGBSignDataset(val_items, mode="webcam_shift", jpeg_cache=jpeg_cache)

    train_loader = ThreadedBatchIter(train_ds, batch_size=16, shuffle=True, max_workers=4)
    val_loader = ThreadedBatchIter(val_ds, batch_size=16, shuffle=False, max_workers=4)
    shift_loader = ThreadedBatchIter(shift_ds, batch_size=16, shuffle=False, max_workers=4)

    model = ImprovedRGBNet(num_classes=NUM_CLASSES, hidden_size=256, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.10)

    cnn_params = list(model.cnn.parameters())
    cnn_ids = {id(p) for p in cnn_params}
    head_params = [p for p in model.parameters() if id(p) not in cnn_ids]

    optimizer = AdamW(
        [
            {"params": cnn_params, "lr": 2.0e-4},
            {"params": head_params, "lr": 5.0e-4},
        ],
        weight_decay=1e-3,
    )
    num_epochs = 26
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    save_path = "final/improved_rgb_model.pth"
    best_f1 = 0.0
    history = []

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        n_steps = len(train_loader)
        for step_idx, batch in enumerate(train_loader, 1):
            frames = batch["frames"].to(device, non_blocking=True)
            labels = batch["label_idx"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(frames)
                loss = criterion(logits, labels)

            scaler.scale(loss / 2.0).backward()
            if step_idx % 2 == 0 or step_idx == n_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_loss += loss.item()

        scheduler.step()
        train_loss /= max(1, len(train_loader))
        val_loss, val_m = evaluate_loader(model, val_loader, criterion, device)
        dt = time.time() - t0

        improved = val_m["f1"] > best_f1
        if improved:
            best_f1 = val_m["f1"]
            torch.save(
                {
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "val_metrics": val_m,
                    "model_state_dict": model.state_dict(),
                },
                save_path,
            )

        mark = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{num_epochs} ({dt:.1f}s) | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_m['acc']:.2f}% | Val F1: {val_m['f1']:.2f}%{mark}"
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **val_m})

    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    _, clean_m = evaluate_loader(model, val_loader, criterion, device)
    _, shift_m = evaluate_loader(model, shift_loader, criterion, device)

    print("\n=== Final ImprovedRGBNet Evaluation ===")
    print(f"Clean Unseen Val       -> Acc: {clean_m['acc']:.2f}% | Macro F1: {clean_m['f1']:.2f}%")
    print(f"Webcam-Shifted Val     -> Acc: {shift_m['acc']:.2f}% | Macro F1: {shift_m['f1']:.2f}%")

    with open("final/improved_rgb_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {"clean_val": clean_m, "webcam_shifted_val": shift_m, "history": history},
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
