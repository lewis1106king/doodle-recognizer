"""Train DoodleCNN on the Quick, Draw! subset and write evaluation artifacts."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import font_manager

from categories import CATEGORIES
from model import DoodleCNN, count_parameters

ROOT = Path(__file__).resolve().parent
FONT_URL = (
    "https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/"
    "packages/pretendard/dist/public/static/Pretendard-Medium.otf"
)


@dataclass
class EvalResult:
    accuracy: float
    top5_accuracy: float
    confusion: np.ndarray
    mistakes: list[tuple[float, int, int, int]]


def ensure_korean_font() -> font_manager.FontProperties:
    font_path = ROOT / "fonts" / "Pretendard-Medium.otf"
    if not font_path.exists():
        font_path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(FONT_URL, headers={"User-Agent": "doodle-recognizer"})
        with urllib.request.urlopen(request, timeout=60) as response:
            font_path.write_bytes(response.read())
    font_manager.fontManager.addfont(str(font_path))
    return font_manager.FontProperties(fname=str(font_path))


def batch_x(images: np.ndarray, index: np.ndarray) -> torch.Tensor:
    chunk = np.ascontiguousarray(images[index])
    return torch.from_numpy(chunk).unsqueeze(1).float().div_(255.0)


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Shift and scale. Background stays 0, which matches the dataset."""
    count, _, height, _ = batch.shape
    scale = 0.88 + 0.24 * torch.rand(count)
    shift = 3 * 2 / height
    tx = (torch.rand(count) * 2 - 1) * shift
    ty = (torch.rand(count) * 2 - 1) * shift
    theta = torch.zeros(count, 2, 3)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, batch.size(), align_corners=False)
    moved = F.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (moved + torch.randn_like(moved) * 0.015).clamp(0, 1)


def batches(index: np.ndarray, batch_size: int, seed: int | None) -> list[np.ndarray]:
    order = index.copy()
    if seed is not None:
        np.random.default_rng(seed).shuffle(order)
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


@torch.inference_mode()
def evaluate(
    model: DoodleCNN,
    images: np.ndarray,
    labels: np.ndarray,
    index: np.ndarray,
    batch_size: int,
    device: torch.device,
    collect_mistakes: bool,
) -> EvalResult:
    model.eval()
    num_classes = len(CATEGORIES)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int32)
    correct = 0
    top5_correct = 0
    total = 0
    mistakes: list[tuple[float, int, int, int]] = []
    for chunk in batches(index, batch_size, None):
        inputs = batch_x(images, chunk).to(device)
        targets = torch.from_numpy(labels[chunk].astype(np.int64)).to(device)
        logits, _ = model(inputs)
        probabilities = torch.softmax(logits, dim=1)
        predicted = probabilities.argmax(dim=1)
        top = torch.topk(probabilities, k=min(5, num_classes), dim=1).indices
        correct += int((predicted == targets).sum())
        top5_correct += int((top == targets.unsqueeze(1)).any(dim=1).sum())
        total += len(chunk)
        gold = targets.cpu().numpy()
        guess = predicted.cpu().numpy()
        confidence = probabilities.max(dim=1).values.cpu().numpy()
        for row, true_label, pred_label, conf in zip(chunk, gold, guess, confidence):
            confusion[int(true_label), int(pred_label)] += 1
            if collect_mistakes and int(true_label) != int(pred_label):
                mistakes.append((float(conf), int(true_label), int(pred_label), int(row)))
    return EvalResult(
        accuracy=correct / max(1, total),
        top5_accuracy=top5_correct / max(1, total),
        confusion=confusion,
        mistakes=mistakes,
    )


def save_augment_preview(
    images: np.ndarray,
    index: np.ndarray,
    path: Path,
    font: font_manager.FontProperties,
) -> None:
    pick = index[:8]
    original = batch_x(images, pick)
    changed = augment(original.clone())
    figure, axes = plt.subplots(2, 8, figsize=(12, 3.4), dpi=120)
    for column in range(8):
        axes[0, column].imshow(1 - original[column, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1, column].imshow(1 - changed[column, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    axes[0, 0].set_title("원본", fontsize=9, fontproperties=font)
    axes[1, 0].set_title("증강", fontsize=9, fontproperties=font)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def apply_font(axis: plt.Axes, font: font_manager.FontProperties) -> None:
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontproperties(font)
    axis.title.set_fontproperties(font)
    axis.xaxis.label.set_fontproperties(font)
    axis.yaxis.label.set_fontproperties(font)


def plot_confusion(confusion: np.ndarray, path: Path, font: font_manager.FontProperties) -> None:
    names = [category.ko for category in CATEGORIES]
    totals = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(confusion, np.maximum(totals, 1))
    figure, axis = plt.subplots(figsize=(14, 12), dpi=130)
    image = axis.imshow(normalized, cmap="Oranges", vmin=0, vmax=1, interpolation="nearest")
    axis.set_xticks(range(len(names)))
    axis.set_yticks(range(len(names)))
    axis.set_xticklabels(names, rotation=90, fontsize=8)
    axis.set_yticklabels(names, fontsize=8)
    axis.set_xlabel("예측")
    axis.set_ylabel("정답")
    axis.set_title("테스트 혼동 행렬 (행은 정답 기준 비율)")
    apply_font(axis, font)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_samples(
    images: np.ndarray,
    labels: np.ndarray,
    split: np.ndarray,
    path: Path,
    font: font_manager.FontProperties,
) -> None:
    columns = 10
    rows = int(np.ceil(len(CATEGORIES) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 1.35, rows * 1.7), dpi=130)
    flat = list(axes.flat)
    for class_index, axis in enumerate(flat):
        axis.axis("off")
        if class_index >= len(CATEGORIES):
            continue
        pool = np.where((labels == class_index) & (split == 2))[0]
        chosen = images[pool[0]]
        axis.imshow(255 - chosen, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.set_title(CATEGORIES[class_index].ko, fontsize=9, pad=2, fontproperties=font)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_mistakes(
    images: np.ndarray,
    mistakes: list[tuple[float, int, int, int]],
    path: Path,
    font: font_manager.FontProperties,
) -> None:
    best: dict[int, tuple[float, int, int, int]] = {}
    for item in mistakes:
        confidence, true_label, _, _ = item
        previous = best.get(true_label)
        if previous is None or confidence > previous[0]:
            best[true_label] = item
    chosen = sorted(best.values(), key=lambda item: item[0], reverse=True)[:16]
    figure, axes = plt.subplots(4, 4, figsize=(10, 11), dpi=130)
    for axis, item in zip(axes.flat, chosen):
        confidence, true_label, pred_label, row = item
        axis.imshow(255 - images[row], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.set_title(
            f"정답 {CATEGORIES[true_label].ko}\n예측 {CATEGORIES[pred_label].ko} {confidence * 100:.0f}%",
            fontsize=9,
            fontproperties=font,
        )
        axis.axis("off")
    for axis in list(axes.flat)[len(chosen) :]:
        axis.axis("off")
    figure.suptitle("확신이 높았지만 틀린 그림", fontproperties=font, fontsize=14)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def per_class_recall(confusion: np.ndarray) -> list[dict[str, object]]:
    rows = []
    for index, category in enumerate(CATEGORIES):
        total = int(confusion[index].sum())
        hit = int(confusion[index, index])
        rows.append(
            {
                "index": index,
                "slug": category.slug,
                "en": category.en,
                "ko": category.ko,
                "recall": hit / total if total else 0.0,
                "support": total,
            }
        )
    return rows


def top_confusions(confusion: np.ndarray, limit: int = 8) -> list[dict[str, object]]:
    pairs: list[tuple[int, int, int]] = []
    for true_label in range(confusion.shape[0]):
        for pred_label in range(confusion.shape[1]):
            if true_label == pred_label:
                continue
            count = int(confusion[true_label, pred_label])
            if count:
                pairs.append((count, true_label, pred_label))
    pairs.sort(reverse=True)
    return [
        {
            "count": count,
            "true_ko": CATEGORIES[true_label].ko,
            "pred_ko": CATEGORIES[pred_label].ko,
            "true_en": CATEGORIES[true_label].en,
            "pred_en": CATEGORIES[pred_label].en,
        }
        for count, true_label, pred_label in pairs[:limit]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the doodle recognizer.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "quickdraw.npz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} threads={torch.get_num_threads()}", flush=True)

    data = np.load(args.data)
    images = data["images"]
    labels = data["labels"].astype(np.int64)
    split = data["split"]
    train_index = np.where(split == 0)[0]
    val_index = np.where(split == 1)[0]
    test_index = np.where(split == 2)[0]
    print(
        f"images={len(images)} train={len(train_index)} val={len(val_index)} test={len(test_index)}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    font = ensure_korean_font()
    preview_index = []
    for class_index in range(min(8, len(CATEGORIES))):
        pool = np.where((labels == class_index) & (split == 2))[0]
        if len(pool):
            preview_index.append(int(pool[0]))
    save_augment_preview(images, np.array(preview_index, dtype=np.int64), args.out_dir / "augment_preview.png", font)
    plot_samples(images, labels, split, args.out_dir / "sample_grid.png", font)

    model = DoodleCNN(num_classes=len(CATEGORIES)).to(device)
    parameters = count_parameters(model)
    print(f"parameters={parameters}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    best_accuracy = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for step, chunk in enumerate(batches(train_index, args.batch_size, args.seed + epoch), start=1):
            inputs = augment(batch_x(images, chunk)).to(device)
            targets = torch.from_numpy(labels[chunk].astype(np.int64)).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(chunk)
            seen += len(chunk)
            if step % 80 == 0:
                print(f"epoch {epoch} step {step} loss {total_loss / seen:.4f}", flush=True)
        schedule.step()
        train_loss = total_loss / max(1, seen)
        validation = evaluate(model, images, labels, val_index, args.batch_size, device, False)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": validation.accuracy,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"epoch {epoch}/{args.epochs} loss={train_loss:.4f} val_acc={validation.accuracy:.4f}",
            flush=True,
        )
        if validation.accuracy > best_accuracy:
            best_accuracy = validation.accuracy
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    checkpoint = {
        "state_dict": best_state,
        "classes": [category.slug for category in CATEGORIES],
        "parameters": parameters,
        "best_epoch": best_epoch,
        "val_accuracy": best_accuracy,
    }
    torch.save(checkpoint, args.out_dir / "doodle_cnn.pt")

    test = evaluate(model, images, labels, test_index, args.batch_size, device, True)
    train_clean = evaluate(model, images, labels, train_index, args.batch_size, device, False)
    plot_confusion(test.confusion, args.out_dir / "confusion_matrix.png", font)
    plot_mistakes(images, test.mistakes, args.out_dir / "mistakes.png", font)

    metrics: dict[str, object] = {
        "model": "DoodleCNN",
        "parameters": parameters,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": 1e-4,
        "label_smoothing": 0.05,
        "augmentation": "scale 0.88-1.12, shift ±3px, gaussian noise 0.015",
        "num_classes": len(CATEGORIES),
        "input": [1, 28, 28],
        "train_images": int(len(train_index)),
        "val_images": int(len(val_index)),
        "test_images": int(len(test_index)),
        "train_accuracy": train_clean.accuracy,
        "val_accuracy": best_accuracy,
        "test_accuracy": test.accuracy,
        "top5_accuracy": test.top5_accuracy,
        "per_class": per_class_recall(test.confusion),
        "top_confusions": top_confusions(test.confusion),
        "history": history,
        "dataset": "Google Quick, Draw! numpy bitmaps",
        "license": "CC BY 4.0",
        "sampling": "stratified windows across each category file, 2000 train / 400 val / 400 test per class",
        "ink": "high values are strokes, background is 0, input is divided by 255",
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"best_epoch={best_epoch} val={best_accuracy:.4f} test={test.accuracy:.4f} top5={test.top5_accuracy:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
