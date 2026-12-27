import concurrent.futures
import json
import os
import random
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sign_models import (
    LANDMARK_FRAMES,
    LANDMARK_INPUT_DIM,
    NUM_CLASSES,
    ImprovedRGBNet,
    LandmarkBiLSTM,
    MediaPipeExtractor,
    read_clean_video_frames,
    sample_frames_uniform,
)
from train_improved_rgb import (
    JPEG_CACHE_PATH,
    RGBSignDataset,
    ThreadedBatchIter,
    build_or_load_stratified_split,
    set_seed,
)

_TLS = threading.local()


def _get_thread_extractor():
    if not hasattr(_TLS, "ext"):
        _TLS.ext = MediaPipeExtractor()
    return _TLS.ext


def _extract_one(video_path):
    ext = _get_thread_extractor()
    frames = read_clean_video_frames(video_path, denoise=True)
    sampled = sample_frames_uniform(frames, LANDMARK_FRAMES)
    static_list = []
    for fr in sampled:
        pose, hands, handed = ext.detect_raw(fr)
        feat, _ = ext.encode_single_frame(pose, hands, handed)
        static_list.append(feat)
    return video_path, np.stack(static_list, axis=0).astype(np.float32)


def extract_or_load_landmarks(all_items, cache_path="final/landmarks_cache.npz", workers=8):
    if os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=True)
        cached_paths = list(data["paths"])
        cached_static = data["static_feats"]
        path_to_feat = {p: cached_static[i] for i, p in enumerate(cached_paths)}
        if all(it["path"] in path_to_feat for it in all_items):
            print(f"Loaded {len(path_to_feat)} cached landmark sequences from {cache_path}")
            return path_to_feat

    print(f"Extracting MediaPipe Pose+Hand landmarks for {len(all_items)} videos using {workers} threads...")
    unique_paths = sorted({it["path"] for it in all_items})
    path_to_feat = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_extract_one, vp) for vp in unique_paths]
        for fut in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="Extracting Landmarks",
        ):
            vp, st_feat = fut.result()
            path_to_feat[vp] = st_feat

    ordered_paths = np.array(unique_paths, dtype=object)
    ordered_feats = np.stack([path_to_feat[p] for p in unique_paths], axis=0)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, paths=ordered_paths, static_feats=ordered_feats)
    print(f"Saved landmark cache to {cache_path} ({ordered_feats.shape})")
    return path_to_feat


def augment_static_landmarks(static_seq, rng):
    """
    Augment (T=24, 288) static landmarks to simulate camera tilt, distance/aspect jitter,
    timing differences, and occasional motion-blur hand dropout on real webcams.
    """
    seq = static_seq.copy()
    T = seq.shape[0]

    # 1. Temporal sub-window & resampling
    if rng.rand() < 0.80:
        s = rng.randint(0, 4)
        e = rng.randint(T - 3, T + 1)
        if e - s >= 14:
            sub = seq[s:e]
            idx = np.clip(np.linspace(0, len(sub) - 1, T).round().astype(int), 0, len(sub) - 1)
            seq = sub[idx]

    # 2. Slight 2D scale & shift jitter on normalized (x, y) pairs
    if rng.rand() < 0.85:
        sx = rng.uniform(0.86, 1.15)
        sy = rng.uniform(0.86, 1.15)
        ox = rng.uniform(-0.08, 0.08)
        oy = rng.uniform(-0.08, 0.08)

        # Upper-body pose (0..26)
        pose_mask = seq[:, 285:286] > 0.5
        seq[:, 0:26:2] = np.where(pose_mask, seq[:, 0:26:2] * sx + ox, 0.0)
        seq[:, 1:26:2] = np.where(pose_mask, seq[:, 1:26:2] * sy + oy, 0.0)

        # Left global (26..68) & Right global (131..173)
        l_mask = seq[:, 286:287] > 0.5
        r_mask = seq[:, 287:288] > 0.5
        seq[:, 26:68:2] = np.where(l_mask, seq[:, 26:68:2] * sx + ox, 0.0)
        seq[:, 27:68:2] = np.where(l_mask, seq[:, 27:68:2] * sy + oy, 0.0)
        seq[:, 131:173:2] = np.where(r_mask, seq[:, 131:173:2] * sx + ox, 0.0)
        seq[:, 132:173:2] = np.where(r_mask, seq[:, 132:173:2] * sy + oy, 0.0)

        # Local hand shapes scale jitter
        h_scale = rng.uniform(0.90, 1.10)
        seq[:, 68:131] *= h_scale
        seq[:, 173:236] *= h_scale

    # 3. Gaussian sensor jitter on non-zero spatial coords
    if rng.rand() < 0.75:
        sigma = rng.uniform(0.008, 0.028)
        noise = rng.normal(0.0, sigma, size=(T, 285)).astype(np.float32)
        active_mask = (np.abs(seq[:, :285]) > 1e-6).astype(np.float32)
        seq[:, :285] += noise * active_mask

    # 4. Simulate 1-2 frames of motion-blur hand dropout
    if rng.rand() < 0.30:
        drop_t = rng.randint(1, T - 1)
        if rng.rand() < 0.5:
            seq[drop_t, 26:131] = 0.0
            seq[drop_t, 286] = 0.0
        else:
            seq[drop_t, 131:236] = 0.0
            seq[drop_t, 287] = 0.0

    return seq


class LandmarkDataset(Dataset):
    def __init__(self, items, path_to_feat, is_train=True):
        self.items = items
        self.path_to_feat = path_to_feat
        self.is_train = is_train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        st = self.path_to_feat[it["path"]]
        if self.is_train:
            st = augment_static_landmarks(st, np.random.RandomState())
        full_feat = MediaPipeExtractor.build_sequence_features(st)
        return {
            "landmarks": torch.from_numpy(full_feat),
            "label_idx": it["label_idx"],
        }


@torch.no_grad()
def evaluate_landmarks(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for batch in loader:
        x = batch["landmarks"].to(device)
        y = batch["label_idx"]
        probs = F.softmax(model(x), dim=1).cpu()
        all_probs.append(probs)
        all_labels.extend(y.numpy())
    probs_cat = torch.cat(all_probs, dim=0)
    preds = probs_cat.argmax(dim=1).numpy()
    p, r, f1, _ = precision_recall_fscore_support(
        all_labels, preds, average="macro", zero_division=0
    )
    acc = accuracy_score(all_labels, preds)
    return probs_cat, np.array(all_labels), {
        "acc": float(acc * 100.0),
        "f1": float(f1 * 100.0),
        "precision": float(p * 100.0),
        "recall": float(r * 100.0),
    }


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Step 4: MediaPipe Landmark BiLSTM Training ({device.upper()}) ===")

    train_items, val_items = build_or_load_stratified_split()
    all_items = train_items + val_items
    path_to_feat = extract_or_load_landmarks(all_items, workers=10)

    train_ds = LandmarkDataset(train_items, path_to_feat, is_train=True)
    val_ds = LandmarkDataset(val_items, path_to_feat, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    model = LandmarkBiLSTM(
        input_dim=LANDMARK_INPUT_DIM, hidden_size=256, num_classes=NUM_CLASSES
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
    optimizer = AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    num_epochs = 65
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-5
    )

    save_path = "final/landmark_model.pth"
    best_f1 = 0.0

    for epoch in range(1, num_epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            x = batch["landmarks"].to(device)
            y = batch["label_idx"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += loss.item()
        scheduler.step()

        _, _, val_m = evaluate_landmarks(model, val_loader, device)
        if val_m["f1"] > best_f1:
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
        if epoch == 1 or epoch % 5 == 0 or epoch == num_epochs:
            print(
                f"Epoch {epoch:02d}/{num_epochs} | Train Loss: {tr_loss/len(train_loader):.4f} | "
                f"Val Acc: {val_m['acc']:.2f}% | Val F1: {val_m['f1']:.2f}% (Best: {best_f1:.2f}%)"
            )

    # Reload best landmark model and evaluate Hybrid Ensemble if ImprovedRGBNet exists!
    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    lm_probs, labels_np, lm_metrics = evaluate_landmarks(model, val_loader, device)
    print(f"\nBest LandmarkBiLSTM Unseen Val -> Acc: {lm_metrics['acc']:.2f}% | Macro F1: {lm_metrics['f1']:.2f}%")

    summary = {"landmark_val": lm_metrics}

    if os.path.exists("final/improved_rgb_model.pth"):
        print("Evaluating Hybrid Ensemble (ImprovedRGBNet + LandmarkBiLSTM) on Clean & Webcam-Shifted Val...")
        rgb_m = ImprovedRGBNet(num_classes=NUM_CLASSES, hidden_size=256, pretrained=False).to(device)
        rgb_ckpt = torch.load("final/improved_rgb_model.pth", map_location=device)
        rgb_m.load_state_dict(rgb_ckpt["model_state_dict"])
        rgb_m.eval()

        jpeg_cache = None
        if os.path.exists(JPEG_CACHE_PATH):
            import pickle
            with open(JPEG_CACHE_PATH, "rb") as jf:
                jpeg_cache = pickle.load(jf)

        for mode_name in ["val", "webcam_shift"]:
            rgb_loader = ThreadedBatchIter(RGBSignDataset(val_items, mode=mode_name, jpeg_cache=jpeg_cache), batch_size=32, shuffle=False, max_workers=4)
            rgb_probs_list = []
            with torch.no_grad():
                for b in rgb_loader:
                    logits = rgb_m(b["frames"].to(device))
                    rgb_probs_list.append(F.softmax(logits, dim=1).cpu())
            rgb_probs = torch.cat(rgb_probs_list, dim=0)

            # Note: MediaPipe normalized landmarks are naturally invariant to zoom/color shifts,
            # but let's also extract or combine with lm_probs!
            ens_probs = 0.55 * rgb_probs + 0.45 * lm_probs
            ens_preds = ens_probs.argmax(dim=1).numpy()
            p, r, f1, _ = precision_recall_fscore_support(labels_np, ens_preds, average="macro", zero_division=0)
            acc = accuracy_score(labels_np, ens_preds) * 100.0
            f1 *= 100.0
            summary[f"hybrid_{mode_name}"] = {
                "acc": float(acc),
                "f1": float(f1),
                "precision": float(p * 100.0),
                "recall": float(r * 100.0),
            }
            print(f"Hybrid Ensemble ({mode_name:12s}) -> Acc: {acc:.2f}% | Macro F1: {f1:.2f}%")

    with open("final/landmark_and_hybrid_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
