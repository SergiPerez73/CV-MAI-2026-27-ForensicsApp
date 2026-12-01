"""Train and apply the Set 11 food and tray segmentation U-Net."""

from __future__ import annotations

from collections.abc import Callable
from colorsys import hsv_to_rgb
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import random
import tkinter as tk
from tkinter import filedialog, ttk
from typing import Any, TypeVar

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from ..base import DetailSwatch, ForensicsTool, ToolResult
from ..utils import add_dialog_buttons, add_numeric_field, create_dialog, wait_for_dialog


ASSETS = Path(__file__).resolve().parents[3] / "sets" / "set1011_images"
DEFAULT_DATASET = ASSETS / "TrayDataset"
IMAGE_SIZE = (208, 128)
FIRST_FOOD_CLASS = 5
TRAY_CLASS_NAMES = (
    "background", "tray", "cutlery", "form", "straw", "meatball", "beef", "roast lamb",
    "beef tomato casserole", "ham", "bean", "cucumber", "leaf", "tomato", "boiled rice",
    "beef mexican meatballs", "spinach and pumpkin risotto", "baked fish", "gravy", "zucchini",
    "carrot", "broccoli", "pumpkin", "celery", "sandwich", "side salad", "tartare sauce",
    "jacket potato", "creamed potato", "bread", "margarine", "soup", "apple", "canned fruit",
    "milk", "vanilla yogurt", "jelly", "custard", "lemon sponge", "juice", "apple juice",
    "orange juice", "water",
)
CLASS_COUNT = len(TRAY_CLASS_NAMES)
VALIDATION_FRACTION = 0.15
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
BINARY_MODEL = "binary-food-unet"
MULTICLASS_MODEL = "multiclass-tray-unet"
Result = TypeVar("Result")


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


def read_class_mask(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        classes = np.asarray(source)
    if classes.ndim == 3:
        classes = classes[..., 0]
    if classes.ndim != 2:
        raise ValueError(f"Expected a 2D class-index mask in {path}.")
    if classes.size and (classes.min() < 0 or classes.max() >= CLASS_COUNT):
        raise ValueError(f"Mask {path} contains class indices outside 0..{CLASS_COUNT - 1}.")
    return np.ascontiguousarray(classes, dtype=np.uint8)


def read_food_mask(path: Path) -> np.ndarray:
    return (read_class_mask(path) >= FIRST_FOOD_CLASS).astype(np.uint8)


class TraySegmentationDataset:
    def __init__(
        self, pairs: list[tuple[Path, Path]], *, augment: bool = False, multiclass: bool = False
    ) -> None:
        self.pairs = pairs
        self.augment = augment
        self.multiclass = multiclass

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        import torch

        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        mask_array = read_class_mask(mask_path) if self.multiclass else read_food_mask(mask_path) * 255
        mask = Image.fromarray(mask_array).resize(IMAGE_SIZE, Image.Resampling.NEAREST)
        if self.augment and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        image_array = np.asarray(image, dtype=np.float32).copy().transpose(2, 0, 1) / 255.0
        if self.multiclass:
            mask_array = np.array(mask, dtype=np.int64)
        else:
            mask_array = np.asarray(mask, dtype=np.float32).copy()[None, ...] / 255.0
        return torch.from_numpy(image_array), torch.from_numpy(mask_array)


def build_unet(out_channels: int = 1):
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
            self.head = nn.Conv2d(c1, out_channels, 1)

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


def _evaluate_multiclass(model, loader, device, torch) -> dict[int, float]:
    confusion = np.zeros((CLASS_COUNT, CLASS_COUNT), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for images, masks in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu().numpy()
            indices = masks.numpy() * CLASS_COUNT + predictions
            confusion += np.bincount(indices.ravel(), minlength=CLASS_COUNT ** 2).reshape(confusion.shape)
    totals = confusion.sum(axis=0) + confusion.sum(axis=1)
    return {index: float(2 * confusion[index, index] / total) for index, total in enumerate(totals) if total}


def train_unet(
    dataset_root: Path,
    output_root: Path,
    *,
    epochs: int,
    batch_size: int,
    progress: Callable[[str], None],
    multiclass: bool = False,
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
    training_data = TraySegmentationDataset([train_pairs[index] for index in training_indices],
                                            augment=True, multiclass=multiclass)
    validation_data = TraySegmentationDataset([train_pairs[index] for index in validation_indices],
                                              multiclass=multiclass)
    test_data = TraySegmentationDataset(test_pairs, multiclass=multiclass)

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
    mode = "Multiclass" if multiclass else "Binary"
    metric = "macro Dice" if multiclass else "Dice"
    progress(f"Starting {mode.lower()} U-Net training on {device.type.upper()}...")

    model = build_unet(CLASS_COUNT if multiclass else 1).to(device)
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
            if multiclass:
                loss = torch.nn.functional.cross_entropy(logits, masks)
            else:
                probabilities = torch.sigmoid(logits)
                bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, masks)
                soft_dice = dice_coefficient(probabilities, masks).mean()
                loss = bce + (1.0 - soft_dice)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)

        train_loss = total_loss / len(training_data)
        if multiclass:
            validation_scores = list(_evaluate_multiclass(model, validation_loader, device, torch).values())
        else:
            validation_scores = _evaluate(model, validation_loader, device, torch)
        validation_dice = float(np.mean(validation_scores))
        history["train_loss"].append(train_loss)
        history["val_dice"].append(validation_dice)
        if validation_dice > best_dice:
            best_dice = validation_dice
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        progress(f"Epoch {epoch}/{epochs}: loss {train_loss:.4f}, validation {metric} {validation_dice:.4f}.")

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")

    model.load_state_dict(best_state)
    test_per_class = _evaluate_multiclass(model, test_loader, device, torch) if multiclass else None
    test_scores = list(test_per_class.values()) if test_per_class is not None else _evaluate(model, test_loader, device, torch)
    test_mean = float(np.mean(test_scores))
    test_std = float(np.std(test_scores))
    checkpoint_path = run_dir / "best_model.pt"
    torch.save({
        "format_version": 1,
        "model": MULTICLASS_MODEL if multiclass else BINARY_MODEL,
        "state_dict": best_state,
        "image_size": [IMAGE_SIZE[1], IMAGE_SIZE[0]],
        **({"class_count": CLASS_COUNT} if multiclass else {"first_food_class": FIRST_FOOD_CLASS}),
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
        "mode": mode.lower(),
        "dice_metric": metric,
        "best_epoch": best_epoch,
        "best_validation_dice": best_dice,
        "test_dice_mean": test_mean,
        "test_dice_std": test_std,
        **({"test_dice_by_class": test_per_class} if multiclass else {}),
        "history": history,
    }, indent=2), encoding="utf-8")

    return ToolResult(message=f"{mode} segmentation model trained and evaluated.", details={
        "Checkpoint": str(checkpoint_path),
        "Training results": str(results_path),
        "Best epoch": best_epoch,
        f"Best validation {metric}": f"{best_dice:.4f}",
        f"Test {metric}": f"{test_mean:.4f}" if multiclass else f"{test_mean:.4f} ± {test_std:.4f}",
        "Device": device.type.upper(),
        "Pairs (train / validation / test)": f"{len(training_indices)} / {validation_count} / {len(test_pairs)}",
    })


def _predict_segmentation(checkpoint_path: Path, image: Image.Image) -> tuple[np.ndarray, dict[str, Any], str]:
    torch = _load_torch()
    device = _choose_device(torch)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError) as error:
        raise ValueError(f"Could not load U-Net checkpoint {checkpoint_path}: {error}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("This checkpoint is not a supported Set 11 U-Net model.")
    model_name = checkpoint.get("model", BINARY_MODEL)
    multiclass = model_name == MULTICLASS_MODEL
    if model_name not in (BINARY_MODEL, MULTICLASS_MODEL) or (
        multiclass and checkpoint.get("class_count") != CLASS_COUNT
    ):
        raise ValueError("This checkpoint is not a supported Set 11 U-Net model.")

    model = build_unet(CLASS_COUNT if multiclass else 1).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    resized = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    image_array = np.asarray(resized, dtype=np.float32).copy().transpose(2, 0, 1) / 255.0
    tensor = torch.from_numpy(image_array).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        if multiclass:
            prediction = logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
        else:
            prediction = torch.sigmoid(logits)[0, 0].cpu().numpy()
    full_prediction = Image.fromarray(prediction).resize(image.size, Image.Resampling.NEAREST)
    return np.asarray(full_prediction), checkpoint, device.type


def _predict_food_probabilities(checkpoint_path: Path, image: Image.Image):
    prediction, checkpoint, device = _predict_segmentation(checkpoint_path, image)
    if checkpoint.get("model") == MULTICLASS_MODEL:
        raise ValueError("Food probabilities require a binary Set 11 checkpoint.")
    return prediction, checkpoint, device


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


def _class_color(index: int) -> tuple[int, int, int]:
    if index == 0:
        return 0, 0, 0
    red, green, blue = hsv_to_rgb(
        (index * 0.61803398875) % 1, 0.65 + 0.15 * (index % 2), 1.0 - 0.14 * (index % 3)
    )
    return round(red * 255), round(green * 255), round(blue * 255)


def render_class_mask(mask: np.ndarray) -> Image.Image:
    result = Image.fromarray(mask.astype(np.uint8))
    result.putpalette([channel for index in range(CLASS_COUNT) for channel in _class_color(index)])
    return result


def render_class_overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    labels = render_class_mask(mask).resize(image.size, Image.Resampling.NEAREST)
    overlay = labels.convert("RGBA")
    alpha = np.where(np.asarray(labels) != 0, 110, 0).astype(np.uint8)
    overlay.putalpha(Image.fromarray(alpha))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def _class_legend(mask: np.ndarray, *, overlay: bool) -> dict[str, DetailSwatch]:
    return {
        f"Class {index}": DetailSwatch("background (transparent)", None)
        if index == 0 and overlay
        else DetailSwatch(TRAY_CLASS_NAMES[index], "#%02x%02x%02x" % _class_color(index))
        for index in np.unique(mask).tolist()
    }


def choose_training_settings(parent: tk.Misc) -> tuple[int, int, bool] | None:
    dialog = create_dialog(parent, title="U-Net training settings")
    epochs = tk.StringVar(master=dialog, value="15")
    batch_size = tk.StringVar(master=dialog, value="16")
    multiclass = tk.BooleanVar(master=dialog)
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
        selected = (epoch_count, batch_count, multiclass.get())
        dialog.destroy()

    add_numeric_field(dialog, "Epochs:", epochs).configure(from_=1, to=1000)
    add_numeric_field(dialog, "Batch size:", batch_size).configure(from_=1, to=128)
    ttk.Checkbutton(dialog, text=f"Multiclass ({CLASS_COUNT} tray classes)", variable=multiclass).pack(
        anchor="w", padx=16, pady=(12, 0)
    )
    ttk.Label(dialog, textvariable=error).pack(padx=16, pady=(8, 0))
    add_dialog_buttons(dialog, apply_settings)
    wait_for_dialog(parent, dialog)
    return selected


def choose_segmentation_settings(parent: tk.Misc, *, multiclass: bool = False) -> tuple[float, str] | None:
    dialog = create_dialog(parent, title="Segmentation settings")
    threshold = tk.StringVar(master=dialog, value="0.5")
    display = tk.StringVar(master=dialog, value="Overlay")
    error = tk.StringVar(master=dialog)
    selected = None

    def apply_settings() -> None:
        nonlocal selected
        value = 0.5
        if not multiclass:
            try:
                value = float(threshold.get())
                if not 0.0 < value < 1.0:
                    raise ValueError
            except ValueError:
                error.set("Enter a threshold greater than 0 and less than 1.")
                return
        selected = (value, display.get().casefold())
        dialog.destroy()

    if not multiclass:
        add_numeric_field(dialog, "Food probability threshold:", threshold).configure(
            from_=0.01, to=0.99, increment=0.05
        )
    row = ttk.Frame(dialog)
    row.pack(fill="x", padx=16, pady=(12, 0))
    ttk.Label(row, text="Display:").pack(side="left")
    ttk.Combobox(
        row, textvariable=display, values=("Overlay", "Mask") if multiclass else ("Overlay", "Mask", "Probability overlay"),
        state="readonly", width=20,
    ).pack(side="right")
    ttk.Label(dialog, textvariable=error).pack(padx=16, pady=(8, 0))
    add_dialog_buttons(dialog, apply_settings)
    wait_for_dialog(parent, dialog)
    return selected


def _publish_progress(message: str, updates: SimpleQueue[str]) -> None:
    print(f"[Set 11] {message}", flush=True)
    updates.put(message)


def _run_with_progress(parent: tk.Misc, title: str, work: Callable[[Callable[[str], None]], Result]) -> Result:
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
    description = "Train a binary food or multiclass tray U-Net and evaluate its best validation checkpoint."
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
        epochs, batch_size, multiclass = settings
        return _run_with_progress(
            parent,
            title=self.title,
            work=lambda progress: train_unet(Path(source), Path(output), epochs=epochs,
                                             batch_size=batch_size, progress=progress, multiclass=multiclass),
        )


class FoodSegmentationTool(ForensicsTool):
    tool_id = "unet_food_segmentation"
    title = "Segment food with trained U-Net"
    category = "Set 11"
    description = "Display binary food or multiclass tray predictions from a saved Set 11 U-Net checkpoint."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        checkpoint = filedialog.askopenfilename(
            parent=parent,
            title="Choose a Set 11 U-Net checkpoint",
            initialdir=ASSETS,
            filetypes=[("PyTorch checkpoints", "*.pt"), ("All files", "*.*")],
        )
        if not checkpoint:
            return None
        image = document.current
        if image is None:
            raise RuntimeError("Open an image before running food segmentation.")

        def segment(progress: Callable[[str], None]) -> tuple[np.ndarray, dict[str, Any], str]:
            progress("Loading U-Net checkpoint and predicting the segmentation mask...")
            return _predict_segmentation(Path(checkpoint), image)

        prediction, metadata, device = _run_with_progress(parent, title=self.title, work=segment)
        multiclass = metadata.get("model") == MULTICLASS_MODEL
        settings = choose_segmentation_settings(parent, multiclass=multiclass)
        if settings is None:
            return None
        threshold, display = settings
        metric = "macro Dice" if multiclass else "Dice"
        details: dict[str, object] = {
            "Checkpoint": Path(checkpoint).name,
            "Display": display.title(),
            "Device": device.upper(),
            f"Best validation {metric}": f"{metadata['best_validation_dice']:.4f}",
        }
        if multiclass:
            result_image = render_class_mask(prediction) if display == "mask" else render_class_overlay(image, prediction)
            details.update(_class_legend(prediction, overlay=display != "mask"))
        else:
            mask = prediction > threshold
            if display == "mask":
                result_image = render_food_mask(mask)
            else:
                result_image = render_food_overlay(
                    image, mask, probability=prediction if display == "probability overlay" else None
                )
            details.update({"Threshold": f"{threshold:.2f}", "Food pixels": f"{mask.mean():.1%}"})
        mode = "Multiclass tray" if multiclass else "Food"
        return ToolResult(message=f"{mode} segmentation {display} created.", image=result_image, details=details)