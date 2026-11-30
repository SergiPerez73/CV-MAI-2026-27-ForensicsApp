"""Train and apply the Set 11 binary food-segmentation U-Net."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import random
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult
from ..utils import add_dialog_buttons, add_numeric_field, create_dialog, wait_for_dialog


ASSETS = Path(__file__).resolve().parents[3] / "sets" / "set1011_images"
DEFAULT_DATASET = ASSETS / "TrayDataset"
IMAGE_SIZE = (208, 128)
FIRST_FOOD_CLASS = 5
CLASS_COUNT = 43
VALIDATION_FRACTION = 0.15
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_image_pairs(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    masks = sorted(path for path in mask_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images or not masks:
        raise ValueError(f"No image/mask files found in {image_dir} and {mask_dir}.")

    masks_by_stem: dict[str, Path] = {}
    for mask in masks:
        stem = mask.stem.casefold()
        if stem in masks_by_stem:
            raise ValueError(f"Duplicate mask filename stem {mask.stem!r} in {mask_dir}.")
        masks_by_stem[stem] = mask

    images_by_stem = {image.stem.casefold(): image for image in images}
    if len(images_by_stem) != len(images):
        raise ValueError(f"Duplicate image filename stems in {image_dir}.")
    if images_by_stem.keys() != masks_by_stem.keys():
        missing_masks = sorted(images_by_stem.keys() - masks_by_stem.keys())
        missing_images = sorted(masks_by_stem.keys() - images_by_stem.keys())
        raise ValueError(
            f"Image/mask filenames do not match in {image_dir.parent}: "
            f"{len(missing_masks)} missing masks, {len(missing_images)} missing images."
        )
    return [(image, masks_by_stem[stem]) for stem, image in sorted(images_by_stem.items())]


def read_food_mask(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        classes = np.asarray(source)
    if classes.ndim == 3:
        classes = classes[..., 0]
    if classes.ndim != 2:
        raise ValueError(f"Expected a 2D class-index mask in {path}.")
    values = np.unique(classes)
    if values.size and values.max() >= CLASS_COUNT:
        raise ValueError(f"Mask {path} contains class indices outside 0..{CLASS_COUNT - 1}.")
    return np.ascontiguousarray(classes >= FIRST_FOOD_CLASS, dtype=np.uint8)


class TraySegmentationDataset:
    def __init__(self, pairs: list[tuple[Path, Path]], *, augment: bool = False) -> None:
        self.pairs = pairs
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        import torch

        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        mask_array = read_food_mask(mask_path) * 255
        mask = Image.fromarray(mask_array).resize(IMAGE_SIZE, Image.Resampling.NEAREST)
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        image_array = np.asarray(image, dtype=np.float32).copy().transpose(2, 0, 1) / 255.0
        mask_array = np.asarray(mask, dtype=np.float32).copy()[None, ...] / 255.0
        return torch.from_numpy(image_array), torch.from_numpy(mask_array)


def build_unet():
    import torch
    from torch import nn

    def conv_block(in_channels: int, out_channels: int):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    class UNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            base = 16
            c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
            self.enc1 = conv_block(3, c1)
            self.enc2 = conv_block(c1, c2)
            self.enc3 = conv_block(c2, c3)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = conv_block(c3, c4)
            self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
            self.dec3 = conv_block(c3 * 2, c3)
            self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
            self.dec2 = conv_block(c2 * 2, c2)
            self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
            self.dec1 = conv_block(c1 * 2, c1)
            self.head = nn.Conv2d(c1, 1, 1)

        def forward(self, image):
            enc1 = self.enc1(image)
            enc2 = self.enc2(self.pool(enc1))
            enc3 = self.enc3(self.pool(enc2))
            bottleneck = self.bottleneck(self.pool(enc3))
            dec3 = self.dec3(torch.cat((self.up3(bottleneck), enc3), dim=1))
            dec2 = self.dec2(torch.cat((self.up2(dec3), enc2), dim=1))
            dec1 = self.dec1(torch.cat((self.up1(dec2), enc1), dim=1))
            return self.head(dec1)

    return UNet()


def dice_coefficient(prediction, target, epsilon: float = 1e-6):
    intersection = (prediction * target).sum(dim=(1, 2, 3))
    total = prediction.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (2 * intersection + epsilon) / (total + epsilon)


def _choose_device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_torch():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError('Install U-Net support with: python -m pip install -e ".[segmentation]"') from error
    return torch


def _evaluate(model, loader, device, torch) -> list[float]:
    scores: list[float] = []
    model.eval()
    with torch.inference_mode():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            predictions = (torch.sigmoid(model(images)) > 0.5).float()
            scores.extend(dice_coefficient(predictions, masks).cpu().tolist())
    return scores


def train_unet(
    dataset_root: Path,
    output_root: Path,
    *,
    epochs: int,
    batch_size: int,
    progress: Callable[[str], None],
) -> ToolResult:
    torch = _load_torch()
    from torch.utils.data import DataLoader

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train_pairs = find_image_pairs(dataset_root / "XTrain", dataset_root / "yTrain")
    test_pairs = find_image_pairs(dataset_root / "XTest", dataset_root / "yTest")
    if len(train_pairs) < 2 or not test_pairs:
        raise ValueError("Training needs at least two training pairs and one test pair.")

    indices = list(range(len(train_pairs)))
    random.Random(SEED).shuffle(indices)
    validation_count = max(1, int(len(indices) * VALIDATION_FRACTION))
    validation_indices = indices[:validation_count]
    training_indices = indices[validation_count:]
    training_data = TraySegmentationDataset([train_pairs[index] for index in training_indices], augment=True)
    validation_data = TraySegmentationDataset([train_pairs[index] for index in validation_indices])
    test_data = TraySegmentationDataset(test_pairs)

    device = _choose_device(torch)
    generator = torch.Generator().manual_seed(SEED)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True, num_workers=0,
                              generator=generator, pin_memory=pin_memory)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False, num_workers=0,
                                   pin_memory=pin_memory)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0,
                             pin_memory=pin_memory)

    run_dir = output_root / f"unet_food_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    progress(f"Loaded {len(training_indices)} training, {validation_count} validation, and {len(test_pairs)} test pairs.")
    progress(f"Starting U-Net training on {device.type.upper()}...")

    model = build_unet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history: dict[str, list[float]] = {"train_loss": [], "val_dice": []}
    best_dice = -1.0
    best_epoch = 0
    best_state: dict[str, Any] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            probabilities = torch.sigmoid(logits)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, masks)
            soft_dice = dice_coefficient(probabilities, masks).mean()
            loss = bce + (1.0 - soft_dice)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)

        train_loss = total_loss / len(training_data)
        validation_scores = _evaluate(model, validation_loader, device, torch)
        validation_dice = float(np.mean(validation_scores))
        history["train_loss"].append(train_loss)
        history["val_dice"].append(validation_dice)
        if validation_dice > best_dice:
            best_dice = validation_dice
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        progress(f"Epoch {epoch}/{epochs}: loss {train_loss:.4f}, validation Dice {validation_dice:.4f}.")

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")

    model.load_state_dict(best_state)
    test_scores = _evaluate(model, test_loader, device, torch)
    test_mean = float(np.mean(test_scores))
    test_std = float(np.std(test_scores))
    checkpoint_path = run_dir / "best_model.pt"
    torch.save({
        "format_version": 1,
        "model": "binary-food-unet",
        "state_dict": best_state,
        "image_size": [IMAGE_SIZE[1], IMAGE_SIZE[0]],
        "first_food_class": FIRST_FOOD_CLASS,
        "best_epoch": best_epoch,
        "best_validation_dice": best_dice,
    }, checkpoint_path)
    results_path = run_dir / "training_results.json"
    results_path.write_text(json.dumps({
        "dataset_root": str(dataset_root.resolve()),
        "train_pairs": len(training_indices),
        "validation_pairs": validation_count,
        "test_pairs": len(test_pairs),
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "device": device.type,
        "best_epoch": best_epoch,
        "best_validation_dice": best_dice,
        "test_dice_mean": test_mean,
        "test_dice_std": test_std,
        "history": history,
    }, indent=2), encoding="utf-8")

    return ToolResult(message="Food segmentation model trained and evaluated.", details={
        "Checkpoint": str(checkpoint_path),
        "Training results": str(results_path),
        "Best epoch": best_epoch,
        "Best validation Dice": f"{best_dice:.4f}",
        "Test Dice": f"{test_mean:.4f} ± {test_std:.4f}",
        "Device": device.type.upper(),
        "Pairs (train / validation / test)": f"{len(training_indices)} / {validation_count} / {len(test_pairs)}",
    })


def _predict_food_probabilities(checkpoint_path: Path, image: Image.Image):
    torch = _load_torch()
    device = _choose_device(torch)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError) as error:
        raise ValueError(f"Could not load U-Net checkpoint {checkpoint_path}: {error}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("This checkpoint is not a supported Set 11 U-Net model.")

    model = build_unet().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    resized = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    image_array = np.asarray(resized, dtype=np.float32).copy().transpose(2, 0, 1) / 255.0
    tensor = torch.from_numpy(image_array).unsqueeze(0).to(device)
    with torch.inference_mode():
        probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    full_probability = Image.fromarray(probability).resize(image.size, Image.Resampling.NEAREST)
    return np.asarray(full_probability), checkpoint, device.type


def predict_food_mask(checkpoint_path: Path, image: Image.Image, *, threshold: float = 0.5):
    if not 0.0 < threshold < 1.0:
        raise ValueError("Threshold must be between 0 and 1.")
    probability, checkpoint, device = _predict_food_probabilities(checkpoint_path, image)
    return probability > threshold, checkpoint, device


def render_food_overlay(
    image: Image.Image, mask: np.ndarray, *, probability: np.ndarray | None = None
) -> Image.Image:
    if mask.ndim != 2:
        raise ValueError("The food mask must be a 2D array.")
    if probability is not None and probability.shape != mask.shape:
        raise ValueError("Food probabilities must match the mask dimensions.")
    opacity = 110 if probability is None else np.rint(probability * 200)
    alpha = np.where(mask, opacity, 0).astype(np.uint8)
    overlay = Image.new("RGBA", image.size, (255, 76, 32, 0))
    overlay.putalpha(Image.fromarray(alpha).resize(image.size, Image.Resampling.NEAREST))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def render_food_mask(mask: np.ndarray) -> Image.Image:
    if mask.ndim != 2:
        raise ValueError("The food mask must be a 2D array.")
    return Image.fromarray(np.asarray(mask, dtype=bool).astype(np.uint8) * 255)


def choose_training_settings(parent: tk.Misc) -> tuple[int, int] | None:
    dialog = create_dialog(parent, title="U-Net training settings")
    epochs = tk.StringVar(master=dialog, value="15")
    batch_size = tk.StringVar(master=dialog, value="16")
    error = tk.StringVar(master=dialog)
    selected = None

    def apply_settings() -> None:
        nonlocal selected
        try:
            epoch_count, batch_count = int(epochs.get()), int(batch_size.get())
            if min(epoch_count, batch_count) < 1:
                raise ValueError
        except ValueError:
            error.set("Enter positive whole numbers for epochs and batch size.")
            return
        selected = (epoch_count, batch_count)
        dialog.destroy()

    add_numeric_field(dialog, "Epochs:", epochs).configure(from_=1, to=1000)
    add_numeric_field(dialog, "Batch size:", batch_size).configure(from_=1, to=128)
    ttk.Label(dialog, textvariable=error).pack(padx=16, pady=(8, 0))
    add_dialog_buttons(dialog, apply_settings)
    wait_for_dialog(parent, dialog)
    return selected


def choose_segmentation_settings(parent: tk.Misc) -> tuple[float, str] | None:
    dialog = create_dialog(parent, title="Segmentation threshold")
    threshold = tk.StringVar(master=dialog, value="0.5")
    display = tk.StringVar(master=dialog, value="Overlay")
    error = tk.StringVar(master=dialog)
    selected = None

    def apply_settings() -> None:
        nonlocal selected
        try:
            value = float(threshold.get())
            if not 0.0 < value < 1.0:
                raise ValueError
        except ValueError:
            error.set("Enter a threshold greater than 0 and less than 1.")
            return
        selected = (value, display.get().casefold())
        dialog.destroy()

    add_numeric_field(dialog, "Food probability threshold:", threshold).configure(
        from_=0.01, to=0.99, increment=0.05
    )
    row = ttk.Frame(dialog)
    row.pack(fill="x", padx=16, pady=(12, 0))
    ttk.Label(row, text="Display:").pack(side="left")
    ttk.Combobox(
        row, textvariable=display, values=("Overlay", "Mask", "Probability overlay"),
        state="readonly", width=20,
    ).pack(side="right")
    ttk.Label(dialog, textvariable=error).pack(padx=16, pady=(8, 0))
    add_dialog_buttons(dialog, apply_settings)
    wait_for_dialog(parent, dialog)
    return selected


def _publish_progress(message: str, updates: SimpleQueue[str]) -> None:
    print(f"[Set 11] {message}", flush=True)
    updates.put(message)


def _run_with_progress(parent: tk.Misc, title: str, work: Callable[[Callable[[str], None]], ToolResult]) -> ToolResult:
    dialog = create_dialog(parent, title=title)
    status = tk.StringVar(master=dialog, value="Preparing...")
    ttk.Label(dialog, textvariable=status, width=64).pack(padx=16, pady=16)
    dialog.protocol("WM_DELETE_WINDOW", lambda: None)
    dialog.grab_set()
    updates: SimpleQueue[str] = SimpleQueue()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(work, lambda message: _publish_progress(message, updates))

        def poll() -> None:
            try:
                while True:
                    status.set(updates.get_nowait())
            except Empty:
                pass
            if future.done():
                dialog.destroy()
            else:
                dialog.after(100, poll)

        dialog.after(100, poll)
        parent.wait_window(dialog)
        return future.result()


class FoodSegmentationTrainingTool(ForensicsTool):
    tool_id = "unet_food_training"
    title = "Train food segmentation (U-Net)"
    category = "Set 11"
    description = "Train a binary food-mask U-Net and evaluate its best validation checkpoint."
    requires_image = False

    def run(self, parent: tk.Misc, _document: ImageDocument) -> ToolResult | None:
        source = filedialog.askdirectory(
            parent=parent,
            title="Choose TrayDataset (containing XTrain, yTrain, XTest, and yTest)",
            initialdir=DEFAULT_DATASET if DEFAULT_DATASET.is_dir() else ASSETS,
            mustexist=True,
        )
        if not source:
            return None
        output = filedialog.askdirectory(parent=parent, title="Choose where to save the U-Net run",
                                         initialdir=ASSETS, mustexist=True)
        if not output:
            return None
        settings = choose_training_settings(parent)
        if settings is None:
            return None
        epochs, batch_size = settings
        return _run_with_progress(
            parent,
            title=self.title,
            work=lambda progress: train_unet(Path(source), Path(output), epochs=epochs,
                                             batch_size=batch_size, progress=progress),
        )


class FoodSegmentationTool(ForensicsTool):
    tool_id = "unet_food_segmentation"
    title = "Segment food with trained U-Net"
    category = "Set 11"
    description = "Overlay the predicted food mask from a saved Set 11 U-Net checkpoint."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        checkpoint = filedialog.askopenfilename(
            parent=parent,
            title="Choose a Set 11 U-Net checkpoint",
            initialdir=ASSETS,
            filetypes=[("PyTorch checkpoints", "*.pt"), ("All files", "*.*")],
        )
        if not checkpoint:
            return None
        settings = choose_segmentation_settings(parent)
        if settings is None:
            return None
        threshold, display = settings
        image = document.current
        if image is None:
            raise RuntimeError("Open an image before running food segmentation.")

        def segment(progress: Callable[[str], None]) -> ToolResult:
            progress("Loading U-Net checkpoint and predicting the food mask...")
            probability, metadata, device = _predict_food_probabilities(Path(checkpoint), image)
            mask = probability > threshold
            foreground = float(mask.mean())
            if display == "mask":
                result_image = render_food_mask(mask)
            else:
                result_image = render_food_overlay(
                    image, mask, probability=probability if display == "probability overlay" else None
                )
            return ToolResult(
                message=f"Food segmentation {display} created.",
                image=result_image,
                details={
                    "Checkpoint": Path(checkpoint).name,
                    "Threshold": f"{threshold:.2f}",
                    "Display": display.title(),
                    "Food pixels": f"{foreground:.1%}",
                    "Best validation Dice": f"{metadata['best_validation_dice']:.4f}",
                    "Device": device.upper(),
                },
            )

        return _run_with_progress(parent, title=self.title, work=segment)