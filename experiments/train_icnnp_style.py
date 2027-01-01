"""Train the opt-in ICNNP-style repository-complexity head on local images."""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.icnnp_style import (  # noqa: E402
    ICNNPStyle,
    MODEL_VARIANT_LABEL,
    repository_complexity_target,
)


CROP_SIZE = 128
SUPPORTED_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".pgm", ".png", ".tif", ".tiff"}
EVALUATION_STEMS = ("lena", "barbara", "peppers", "yacht")


def list_training_images(data_dir: Path, max_images: int, seed: int) -> list[Path]:
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Training data directory does not exist: {data_dir}")
    candidates = [
        path
        for path in sorted(data_dir.rglob("*"))
        if path.is_file()
        and path.suffix.casefold() in SUPPORTED_SUFFIXES
        and not any(
            path.stem.casefold().startswith(name)
            for name in EVALUATION_STEMS
        )
    ]
    if len(candidates) < max_images:
        raise ValueError(
            f"Need at least {max_images} training images after excluding evaluation "
            f"images; found {len(candidates)} in {data_dir}"
        )
    if len(candidates) == max_images:
        return candidates
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(len(candidates), size=max_images, replace=False))
    return [candidates[int(index)] for index in selected]


def make_sparse_input(crop: np.ndarray, pass_number: int) -> np.ndarray:
    height, width = crop.shape
    rows, cols = np.indices(crop.shape)
    targets = (
        (rows > 0)
        & (rows < height - 1)
        & (cols > 0)
        & (cols < width - 1)
        & (((rows + cols) & 1) == pass_number)
    )
    source = np.zeros(crop.shape, dtype=np.float32)
    target_rows, target_cols = rows[targets], cols[targets]
    source[target_rows - 1, target_cols] = crop[target_rows - 1, target_cols]
    source[target_rows + 1, target_cols] = crop[target_rows + 1, target_cols]
    source[target_rows, target_cols - 1] = crop[target_rows, target_cols - 1]
    source[target_rows, target_cols + 1] = crop[target_rows, target_cols + 1]
    if pass_number == 1:
        source = np.rot90(source, k=3).copy()
    return source[None, :, :]


def make_training_sample(
    crop: np.ndarray,
    origin: tuple[int, int],
    pass_number: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pass_number not in (0, 1):
        raise ValueError(f"pass_number must be 0 or 1; got {pass_number}")
    top, left = origin
    if top < 0 or left < 0 or top % 2 or left % 2:
        raise ValueError(f"Crop origin must be non-negative and even; got {origin}")
    if crop.shape != (CROP_SIZE, CROP_SIZE):
        raise ValueError(f"Expected a {CROP_SIZE}x{CROP_SIZE} crop; got {crop.shape}")

    target = repository_complexity_target(crop) / np.float32(255.0)
    center_rows = np.arange(1, CROP_SIZE - 1, dtype=np.int64) + top
    center_cols = np.arange(1, CROP_SIZE - 1, dtype=np.int64) + left
    mask = ((center_rows[:, None] + center_cols[None, :]) & 1) == pass_number
    source = make_sparse_input(crop, pass_number)
    if pass_number == 1:
        target = np.rot90(target, k=3).copy()
        mask = np.rot90(mask, k=3).copy()
    return source.astype(np.float32, copy=False), target[None], mask[None]


def load_grayscale(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not decode training image: {path}")
    if image.ndim != 2 or min(image.shape) < CROP_SIZE:
        raise ValueError(
            f"Training image must be grayscale and at least {CROP_SIZE}x{CROP_SIZE}: "
            f"{path} has shape {image.shape}"
        )
    return image


def epoch_batches(
    paths: list[Path],
    *,
    seed: int,
    epoch: int,
    batch_size: int,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed + epoch)
    order = rng.permutation(len(paths))
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    for path_index in order:
        image = load_grayscale(paths[int(path_index)])
        max_top = image.shape[0] - CROP_SIZE
        max_left = image.shape[1] - CROP_SIZE
        top_choices = np.arange(0, max_top + 1, 2)
        left_choices = np.arange(0, max_left + 1, 2)
        top = int(rng.choice(top_choices))
        left = int(rng.choice(left_choices))
        crop = image[top : top + CROP_SIZE, left : left + CROP_SIZE]

        for pass_number in rng.permutation((0, 1)):
            sample = make_training_sample(crop, (top, left), int(pass_number))
            inputs.append(sample[0])
            targets.append(sample[1])
            masks.append(sample[2])
            if len(inputs) == batch_size:
                yield np.stack(inputs), np.stack(targets), np.stack(masks)
                inputs.clear()
                targets.clear()
                masks.clear()

    if inputs:
        yield np.stack(inputs), np.stack(targets), np.stack(masks)


def load_backbone(checkpoint_path: Path) -> ICNNPStyle:
    from model.cnnp import CNNP

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CNNP checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError("CNNP checkpoint must contain a state-dict mapping")
    backbone = CNNP()
    backbone.load_state_dict(checkpoint, strict=True)
    return ICNNPStyle(backbone)


def train_batch(
    model: ICNNPStyle,
    optimizer: torch.optim.Optimizer,
    batch: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    update: bool,
) -> float:
    inputs, targets, masks = (
        torch.from_numpy(part).to(dtype=torch.float32) for part in batch
    )
    optimizer.zero_grad(set_to_none=True)
    predictions = model(inputs)
    selected = masks.bool()
    if not torch.any(selected):
        raise ValueError("Training batch contains no selected-parity target pixels")
    loss = F.mse_loss(predictions[selected], targets[selected])
    loss.backward()
    if update:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach())


def run(args: argparse.Namespace) -> int:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)

    paths = list_training_images(args.data_dir, args.max_images, args.seed)
    model = load_backbone(args.checkpoint).cpu()
    model.train()
    optimizer = torch.optim.Adam(
        model.complexity_head.parameters(),
        lr=1e-3,
        weight_decay=1e-3,
    )
    total_batches = math.ceil(len(paths) * 2 / args.batch_size)

    preflight_batches = epoch_batches(
        paths, seed=args.seed, epoch=0, batch_size=args.batch_size
    )
    start = time.perf_counter()
    measured = 0
    for batch in preflight_batches:
        train_batch(model, optimizer, batch, update=False)
        measured += 1
        if measured >= min(args.preflight_batches, total_batches):
            break
    if measured == 0:
        raise RuntimeError("Preflight produced no training batches")
    seconds_per_batch = (time.perf_counter() - start) / measured
    estimated_epoch_seconds = seconds_per_batch * total_batches * 1.15
    estimated_total_minutes = estimated_epoch_seconds * args.epochs / 60.0
    print(
        f"Preflight: {seconds_per_batch:.3f}s/batch; "
        f"estimated {estimated_epoch_seconds / 60.0:.2f} min/epoch, "
        f"{estimated_total_minutes:.2f} min total.",
        flush=True,
    )
    if estimated_total_minutes > args.max_total_minutes:
        print(
            f"Stopping before training: projected {args.epochs}-epoch run exceeds "
            f"{args.max_total_minutes:.1f} minutes.",
            flush=True,
        )
        return 2

    started_all = time.perf_counter()
    for epoch in range(args.epochs):
        started_epoch = time.perf_counter()
        losses = []
        for batch in epoch_batches(
            paths, seed=args.seed, epoch=epoch, batch_size=args.batch_size
        ):
            losses.append(train_batch(model, optimizer, batch, update=True))
        epoch_seconds = time.perf_counter() - started_epoch
        projected_total = (time.perf_counter() - started_all) / (epoch + 1) * args.epochs
        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"{epoch_seconds / 60.0:.2f} min, "
            f"loss={float(np.mean(losses)):.8f}, "
            f"projected total={projected_total / 60.0:.2f} min",
            flush=True,
        )
        if projected_total / 60.0 > args.max_total_minutes:
            print(
                f"Stopping: projected full run exceeds "
                f"{args.max_total_minutes:.1f} minutes.",
                flush=True,
            )
            return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.complexity_head.state_dict(),
            "model_variant": MODEL_VARIANT_LABEL,
            "seed": args.seed,
            "epochs": args.epochs,
            "max_images": args.max_images,
            "crop_size": CROP_SIZE,
        },
        args.output,
    )
    print(f"Saved trained head to {args.output}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "model_parameter" / "model_state.pth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "model_parameter"
        / "icnnp_style_repository_complexity_head.pth",
    )
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--preflight-batches", type=int, default=10)
    parser.add_argument("--max-total-minutes", type=float, default=90.0)
    args = parser.parse_args()
    if args.max_images < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("max-images, epochs, and batch-size must be positive")
    if args.preflight_batches < 1 or args.max_total_minutes <= 0:
        parser.error("preflight-batches and max-total-minutes must be positive")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
