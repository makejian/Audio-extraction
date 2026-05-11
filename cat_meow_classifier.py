import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


@dataclass
class TrainConfig:
    sample_rate: int = 22050
    n_mels: int = 64
    hop_length: int = 256
    win_length: int = 1024
    duration: float = 5.0
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"
    augment: bool = True
    early_stop_patience: int = 0


class AudioFolderDataset(Dataset):
    def __init__(
        self,
        root: Path,
        config: TrainConfig,
        class_to_idx: Dict[str, int],
        augment: bool = False,
    ):
        self.root = root
        self.config = config
        self.class_to_idx = class_to_idx
        self.augment = augment
        self.samples: List[Tuple[Path, int]] = []
        self._collect()

    @staticmethod
    def discover_classes(root: Path) -> Dict[str, int]:
        classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
        if not classes:
            raise ValueError(f"No class folders found under: {root}")
        return {name: idx for idx, name in enumerate(classes)}

    def _collect(self) -> None:
        for class_name, class_id in self.class_to_idx.items():
            class_dir = self.root / class_name
            if not class_dir.exists() or not class_dir.is_dir():
                continue
            for path in class_dir.rglob("*"):
                if path.is_file() and path.suffix.lower() in AUDIO_EXTS:
                    self.samples.append((path, class_id))

        if not self.samples:
            raise ValueError(f"No audio files found under: {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def _random_gain(self, audio: np.ndarray) -> np.ndarray:
        gain = np.random.uniform(0.7, 1.3)
        return audio * gain

    def _random_noise(self, audio: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, 0.005, size=audio.shape)
        return audio + noise

    def _random_shift(self, audio: np.ndarray) -> np.ndarray:
        max_shift = int(0.05 * len(audio))
        shift = np.random.randint(-max_shift, max_shift + 1)
        return np.roll(audio, shift)

    def _augment(self, audio: np.ndarray) -> np.ndarray:
        if np.random.rand() < 0.6:
            audio = self._random_gain(audio)
        if np.random.rand() < 0.6:
            audio = self._random_noise(audio)
        if np.random.rand() < 0.4:
            audio = self._random_shift(audio)
        return audio

    def _load_audio(self, path: Path) -> np.ndarray:
        audio, _ = librosa.load(path, sr=self.config.sample_rate, mono=True)
        target_len = int(self.config.duration * self.config.sample_rate)
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        elif len(audio) > target_len:
            max_start = len(audio) - target_len
            start = np.random.randint(0, max_start + 1) if self.augment else 0
            audio = audio[start : start + target_len]
        if self.augment:
            audio = self._augment(audio)
        return audio

    def _to_mel(self, audio: np.ndarray) -> np.ndarray:
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.config.sample_rate,
            n_mels=self.config.n_mels,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        return mel_db

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[idx]
        audio = self._load_audio(path)
        mel = self._to_mel(audio)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)
        return mel, torch.tensor(label, dtype=torch.long)


class MeowClassifier:
    def __init__(self, model_path: Path, config: TrainConfig):
        self.config = config
        self.device = torch.device(config.device)

        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            self.class_names = checkpoint.get("classes", ["non_meow", "meow"])
            num_classes = len(self.class_names)
            state_dict = checkpoint["state_dict"]
        else:
            self.class_names = ["non_meow", "meow"]
            num_classes = 2
            state_dict = checkpoint

        self.model = StrongCNN(config.n_mels, num_classes=num_classes)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.model.to(self.device)

    def predict(self, audio: np.ndarray, top_k: int = 3) -> Dict[str, object]:
        target_len = int(self.config.duration * self.config.sample_rate)
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.config.sample_rate,
            n_mels=self.config.n_mels,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)

        tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        top_k = max(1, min(top_k, len(self.class_names)))
        top_indices = np.argsort(probs)[::-1][:top_k]

        return {
            "pred_idx": pred_idx,
            "pred_label": self.class_names[pred_idx],
            "pred_prob": float(probs[pred_idx]),
            "top_k": [
                {"label": self.class_names[int(i)], "prob": float(probs[int(i)])}
                for i in top_indices
            ],
        }


class StrongCNN(nn.Module):
    def __init__(self, n_mels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.3),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.4),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def compute_class_weights(dataset: AudioFolderDataset, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, label in dataset.samples:
        counts[label] += 1

    if (counts == 0).any():
        raise ValueError(f"Some classes have zero samples in train split: {counts.tolist()}")

    total = counts.sum()
    weights = total / (num_classes * counts.astype(np.float64))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_report(cm: np.ndarray, class_names: List[str]) -> List[Dict[str, float]]:
    report: List[Dict[str, float]] = []
    for i, class_name in enumerate(class_names):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        support = float(cm[i, :].sum())

        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-12)

        report.append(
            {
                "class": class_name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return report


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    num_classes: int,
    class_names: List[str],
) -> Dict[str, object]:
    model.eval()
    losses = []
    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            loss = criterion(logits, labels)
            losses.append(loss.item())

            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    y_true = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)

    cm = confusion_matrix_np(y_true, y_pred, num_classes) if y_true.size > 0 else np.zeros((num_classes, num_classes), dtype=np.int64)
    acc = float((y_pred == y_true).mean()) if y_true.size > 0 else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    class_metrics = per_class_report(cm, class_names)
    macro_f1 = float(np.mean([m["f1"] for m in class_metrics])) if class_metrics else 0.0

    return {
        "loss": avg_loss,
        "acc": acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm.tolist(),
        "per_class": class_metrics,
    }


def _resolve_eval_split(dataset_root: Path) -> str:
    if (dataset_root / "val").exists():
        return "val"
    if (dataset_root / "test").exists():
        return "test"
    raise ValueError("Missing evaluation split. Expected dataset_root/val or dataset_root/test")


def train(config: TrainConfig, dataset_root: Path, output_path: Path) -> Dict[str, object]:
    train_root = dataset_root / "train"
    if not train_root.exists():
        raise ValueError(f"Missing train split: {train_root}")

    eval_split = _resolve_eval_split(dataset_root)
    eval_root = dataset_root / eval_split

    class_to_idx = AudioFolderDataset.discover_classes(train_root)
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]

    train_ds = AudioFolderDataset(train_root, config, class_to_idx, augment=config.augment)
    eval_ds = AudioFolderDataset(eval_root, config, class_to_idx, augment=False)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=config.batch_size, shuffle=False)

    device = torch.device(config.device)
    model = StrongCNN(config.n_mels, num_classes=len(class_to_idx)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    class_weights = compute_class_weights(train_ds, len(class_to_idx), device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_eval_loss = math.inf
    best_eval_acc = 0.0
    best_epoch = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_losses = []
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_train = float(np.mean(train_losses)) if train_losses else 0.0
        eval_metrics = evaluate(
            model,
            eval_loader,
            device,
            criterion,
            num_classes=len(class_to_idx),
            class_names=class_names,
        )

        epoch_log = {
            "epoch": epoch,
            "train_loss": avg_train,
            f"{eval_split}_loss": eval_metrics["loss"],
            f"{eval_split}_acc": eval_metrics["acc"],
            f"{eval_split}_macro_f1": eval_metrics["macro_f1"],
        }
        print(json.dumps(epoch_log, ensure_ascii=False))

        if eval_metrics["loss"] < best_eval_loss:
            best_eval_loss = float(eval_metrics["loss"])
            best_eval_acc = float(eval_metrics["acc"])
            best_epoch = epoch
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": class_names,
                    "class_weights": class_weights.detach().cpu().tolist(),
                    "config": asdict(config),
                    "best_epoch": best_epoch,
                    f"best_{eval_split}_loss": best_eval_loss,
                    f"best_{eval_split}_acc": best_eval_acc,
                },
                output_path,
            )
        elif config.early_stop_patience and (epoch - best_epoch) >= config.early_stop_patience:
            print(json.dumps({"early_stop": True, "epoch": epoch}, ensure_ascii=False))
            break

    best_ckpt = torch.load(output_path, map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])

    final_eval_metrics = evaluate(
        model,
        eval_loader,
        device,
        criterion,
        num_classes=len(class_to_idx),
        class_names=class_names,
    )

    return {
        "num_classes": len(class_to_idx),
        "classes": class_names,
        "class_weights": class_weights.detach().cpu().tolist(),
        "best_epoch": int(best_ckpt.get("best_epoch", best_epoch)),
        f"best_{eval_split}_loss": float(best_ckpt.get(f"best_{eval_split}_loss", best_eval_loss)),
        f"best_{eval_split}_acc": float(best_ckpt.get(f"best_{eval_split}_acc", best_eval_acc)),
        f"{eval_split}_loss": final_eval_metrics["loss"],
        f"{eval_split}_acc": final_eval_metrics["acc"],
        f"{eval_split}_macro_f1": final_eval_metrics["macro_f1"],
        "confusion_matrix": final_eval_metrics["confusion_matrix"],
        "per_class": final_eval_metrics["per_class"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a multi-class cat vocalization classifier. "
            "Directory format: dataset/{train,val|test}/{class_name}/*.wav"
        )
    )
    parser.add_argument("dataset", help="Dataset root directory")
    parser.add_argument("--output", default="models/meow_cnn.pt", help="Path to save model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable data augmentation",
    )
    parser.add_argument(
        "--early-stop",
        type=int,
        default=0,
        help="Early stop patience epochs (0 disables)",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        duration=args.duration,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=args.device,
        augment=not args.no_augment,
        early_stop_patience=args.early_stop,
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)
    output_path = Path(args.output)
    metrics = train(config, Path(args.dataset), output_path)
    print(json.dumps({"status": "done", "metrics": metrics}, ensure_ascii=False))


if __name__ == "__main__":
    main()
