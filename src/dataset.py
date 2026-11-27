"""Dataset loader, clip sampling, ultrasound augmentation, and ground-truth helpers."""

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path="configs/default_config.yaml"):
    """Load the YAML config file."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_str):
    """Turn a relative project path into an absolute path."""
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def set_seed(seed=42):
    """Set random seeds so experiments are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Use NVIDIA GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_echonet_root(preferred_root="data/EchoNet-Dynamic"):
    """Find the EchoNet-Dynamic folder containing FileList.csv and Videos/."""
    candidates = [
        resolve_path(preferred_root),
        PROJECT_ROOT / "data" / "EchoNet-Dynamic",
        PROJECT_ROOT / "Data" / "EchoNet-Dynamic",
        PROJECT_ROOT.parent / "data" / "EchoNet-Dynamic",
    ]
    for folder in candidates:
        if (folder / "FileList.csv").exists() and (folder / "Videos").is_dir():
            return folder
    raise FileNotFoundError("Could not find EchoNet-Dynamic with FileList.csv and Videos/.")


def resolve_video_path(data_root, filename):
    """Find a .avi file inside Videos/ whether or not .avi is already in filename."""
    stem = Path(str(filename).strip()).stem
    video_dir = Path(data_root) / "Videos"
    path = video_dir / f"{stem}.avi"
    if path.exists():
        return path
    raise FileNotFoundError(f"Video not found: {path}")


def read_video_frames(video_path, image_size=112):
    """Read an echocardiogram .avi into a float32 array (N, H, W) scaled to [0, 1]."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if frame.shape[0] != image_size or frame.shape[1] != image_size:
            frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()

    if len(frames) == 0:
        raise RuntimeError(f"Empty video: {video_path}")
    return np.asarray(frames, dtype=np.float32) / 255.0


def sample_clip_indices(num_frames, clip_length, random_start=False, offset_frac=None):
    """Pick a contiguous window of T frames so cardiac wall speed stays at ~50 FPS."""
    if num_frames >= clip_length:
        max_start = num_frames - clip_length
        if random_start:
            start = int(np.random.randint(0, max_start + 1))
        elif offset_frac is not None:
            start = int(round(max_start * float(np.clip(offset_frac, 0.0, 1.0))))
        else:
            start = max_start // 2
        return np.arange(start, start + clip_length, dtype=np.int64)

    # If a video is shorter than T frames, reflect-loop it smoothly instead of freezing.
    base = np.arange(num_frames, dtype=np.int64)
    cycle = np.concatenate([base, base[-2:0:-1]]) if num_frames > 1 else base
    reps = int(np.ceil(clip_length / len(cycle)))
    return np.tile(cycle, reps)[:clip_length]


def augment_clip(clip):
    """Light spatial + brightness augmentation applied identically to every frame in a clip."""
    if np.random.rand() < 0.5:
        clip = clip[:, :, ::-1].copy()

    if np.random.rand() < 0.7:
        pad = 4
        t, h, w = clip.shape
        padded = np.pad(clip, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
        top = int(np.random.randint(0, 2 * pad + 1))
        left = int(np.random.randint(0, 2 * pad + 1))
        clip = padded[:, top : top + h, left : left + w]

    if np.random.rand() < 0.7:
        gain = float(np.random.uniform(0.88, 1.12))
        bias = float(np.random.uniform(-0.04, 0.04))
        clip = np.clip(clip * gain + bias, 0.0, 1.0)

    if np.random.rand() < 0.4:
        noise = np.random.normal(1.0, 0.025, size=clip.shape).astype(np.float32)
        clip = np.clip(clip * noise, 0.0, 1.0)

    return clip


def normalize_clip(clip):
    """Standardize pixel values to match pretrained ResNet-18 expectations."""
    return (clip - 0.45) / 0.225


def sample_multi_clips(video_path, clip_length=64, image_size=112, num_clips=4):
    """Extract K overlapping clips from one video for prediction stability testing."""
    frames = read_video_frames(video_path, image_size=image_size)
    offsets = np.linspace(0.0, 1.0, num_clips) if num_clips > 1 else [0.5]
    clips = []
    for frac in offsets:
        idx = sample_clip_indices(len(frames), clip_length, random_start=False, offset_frac=frac)
        clip = normalize_clip(frames[idx])
        clips.append(torch.from_numpy(clip).unsqueeze(1))  # (T, 1, H, W)
    return torch.stack(clips, dim=0), len(frames)  # (K, T, 1, H, W)


class EchoNetDataset(Dataset):
    """Loads EchoNet-Dynamic clips using the official TRAIN / VAL / TEST splits."""

    def __init__(self, data_root="data/EchoNet-Dynamic", split="TRAIN", clip_length=64, image_size=112, augment=False, limit=0):
        self.root = find_echonet_root(data_root)
        self.split = split.strip().upper()
        self.clip_length = int(clip_length)
        self.image_size = int(image_size)
        self.augment = bool(augment)

        df = pd.read_csv(self.root / "FileList.csv")
        df = df[df["Split"].astype(str).str.strip().str.upper() == self.split].reset_index(drop=True)
        if limit and int(limit) > 0:
            df = df.iloc[: int(limit)].reset_index(drop=True)
        self.table = df

    def __len__(self):
        return len(self.table)

    def __getitem__(self, idx):
        row = self.table.iloc[idx]
        filename = str(row["FileName"]).strip()
        video_path = resolve_video_path(self.root, filename)

        frames = read_video_frames(video_path, image_size=self.image_size)
        indices = sample_clip_indices(len(frames), self.clip_length, random_start=(self.split == "TRAIN"))
        clip = frames[indices]

        if self.augment:
            clip = augment_clip(clip)

        clip = normalize_clip(clip)
        video_tensor = torch.from_numpy(clip).unsqueeze(1)  # (T, 1, H, W)

        return {
            "video": video_tensor,
            "ef": torch.tensor(float(row["EF"]), dtype=torch.float32),
            "filename": Path(filename).stem,
            "frame_indices": torch.from_numpy(indices),
        }


def parse_volume_tracings(data_root="data/EchoNet-Dynamic"):
    """Extract ground-truth ED and ES frame indices from VolumeTracings.csv.

    Larger summed left-ventricle tracing length = End-Diastole (ED).
    Smaller summed left-ventricle tracing length = End-Systole (ES).
    """
    root = find_echonet_root(data_root)
    traces = pd.read_csv(root / "VolumeTracings.csv")
    traces["stem"] = traces["FileName"].astype(str).str.strip().apply(lambda s: Path(s).stem)
    traces["chord_len"] = np.sqrt((traces["X2"] - traces["X1"]) ** 2 + (traces["Y2"] - traces["Y1"]) ** 2)

    grouped = traces.groupby(["stem", "Frame"], as_index=False)["chord_len"].sum()
    counts = grouped.groupby("stem")["Frame"].nunique()
    valid_stems = counts[counts == 2].index
    grouped = grouped[grouped["stem"].isin(valid_stems)].sort_values(["stem", "chord_len"])

    es_rows = grouped.groupby("stem", as_index=False).first()
    ed_rows = grouped.groupby("stem", as_index=False).last()

    return pd.DataFrame({
        "stem": ed_rows["stem"].values,
        "ed_frame": ed_rows["Frame"].astype(int).values,
        "es_frame": es_rows["Frame"].astype(int).values,
    })


def lookup_video_info(video_path_or_name, data_root="data/EchoNet-Dynamic"):
    """Look up EF, Split, ED frame, and ES frame for one video (used in UI)."""
    root = find_echonet_root(data_root)
    stem = Path(str(video_path_or_name)).stem
    info = {"stem": stem, "ef": None, "split": None, "ed_frame": None, "es_frame": None}

    filelist = pd.read_csv(root / "FileList.csv")
    filelist["stem"] = filelist["FileName"].astype(str).str.strip().apply(lambda s: Path(s).stem)
    match = filelist[filelist["stem"] == stem]
    if not match.empty:
        info["ef"] = float(match.iloc[0]["EF"])
        info["split"] = str(match.iloc[0]["Split"])

    trace_file = root / "VolumeTracings.csv"
    if trace_file.exists():
        traces = pd.read_csv(trace_file)
        sub = traces[traces["FileName"].astype(str).str.contains(stem, regex=False)].copy()
        if not sub.empty:
            sub["chord_len"] = np.sqrt((sub["X2"] - sub["X1"]) ** 2 + (sub["Y2"] - sub["Y1"]) ** 2)
            grouped = sub.groupby("Frame", as_index=False)["chord_len"].sum().sort_values("chord_len")
            if len(grouped) >= 2:
                info["es_frame"] = int(grouped.iloc[0]["Frame"])
                info["ed_frame"] = int(grouped.iloc[-1]["Frame"])
    return info
