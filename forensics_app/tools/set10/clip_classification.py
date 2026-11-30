"""Zero-shot image classification with OpenAI CLIP."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from matplotlib.figure import Figure
from PIL import Image

from forensics_app.core import ImageDocument
from ..base import ForensicsTool, ToolResult
from ..utils import create_dialog, figure_to_image, wait_for_dialog


MODEL_NAME = "openai/clip-vit-base-patch32"
_MODEL = None


def parse_candidates(text: str) -> list[str]:
    candidates = [line.strip() for line in text.splitlines() if line.strip()]
    if len(candidates) < 2:
        raise ValueError("Enter at least two candidate descriptions, one per line.")
    if len({candidate.casefold() for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate descriptions must be unique.")
    return candidates


def load_clip_model():
    global _MODEL
    if _MODEL is None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as error:
            raise RuntimeError('Install CLIP support with: python -m pip install -e ".[clip]"') from error

        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
        processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        _MODEL = (model, processor, device)
    return _MODEL


def _embedding_tensor(output, torch):
    if torch.is_tensor(output):
        return output
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    if hasattr(output, "image_embeds"):
        return output.image_embeds
    if hasattr(output, "text_embeds"):
        return output.text_embeds
    raise TypeError("CLIP returned an unsupported embedding type.")


def classify_image(image: Image.Image, candidates: list[str]) -> tuple[list[tuple[str, float]], str]:
    import torch
    import torch.nn.functional as F

    model, processor, device = load_clip_model()
    image_inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
    text_inputs = processor(text=candidates, return_tensors="pt", padding=True, truncation=True).to(device)

    with torch.inference_mode():
        image_features = _embedding_tensor(model.get_image_features(**image_inputs), torch)
        text_features = _embedding_tensor(model.get_text_features(**text_inputs), torch)
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        probabilities = (model.logit_scale.exp() * image_features @ text_features.T).softmax(dim=-1)[0]

    ranked = sorted(zip(candidates, probabilities.cpu().tolist()), key=lambda item: item[1], reverse=True)
    return ranked, str(device)


def render_classification_result(
    image: Image.Image,
    ranked: list[tuple[str, float]],
) -> Image.Image:
    if not ranked:
        raise ValueError("At least one ranked candidate is required to render the result.")
    labels = [label for label, _ in ranked]
    probabilities = [probability for _, probability in ranked]
    figure = Figure(figsize=(11, max(3.5, 0.42 * len(ranked) + 1.3)), dpi=110, layout="constrained")
    image_axis, chart_axis = figure.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1.45)})
    image_axis.imshow(image.convert("RGB"))
    image_axis.set_title(labels[0])
    image_axis.axis("off")

    positions = list(range(len(ranked)))
    chart_axis.barh(positions, probabilities, color="#3d70a5", height=0.72)
    chart_axis.set_yticks(positions, labels=labels)
    chart_axis.invert_yaxis()
    chart_axis.set_xlim(0, 1.04)
    chart_axis.set_xlabel("probability")
    chart_axis.set_title("CLIP candidate probabilities")
    chart_axis.set_axisbelow(True)
    chart_axis.grid(axis="x", color="#d9dee5", linewidth=0.8)
    for position, probability in enumerate(probabilities):
        inside_bar = probability >= 0.88
        chart_axis.text(
            probability - 0.015 if inside_bar else probability + 0.015,
            position,
            f"{probability:.2f}",
            ha="right" if inside_bar else "left",
            va="center",
            color="white" if inside_bar else "#20252b",
        )
    return figure_to_image(figure)


def choose_candidates(parent: tk.Misc) -> list[str] | None:
    dialog = create_dialog(parent, title="CLIP zero-shot classification")
    ttk.Label(dialog, text="Enter one candidate description per line:").pack(
        anchor="w", padx=14, pady=(14, 6)
    )
    text = tk.Text(dialog, width=58, height=12, wrap="word")
    text.pack(padx=14, pady=(0, 8))
    ttk.Label(dialog, text="Use complete descriptions or short class names.").pack(
        anchor="w", padx=14, pady=(0, 8)
    )
    error_text = tk.StringVar(master=dialog)
    ttk.Label(dialog, textvariable=error_text, foreground="#a12622").pack(anchor="w", padx=14)
    selected: list[str] | None = None

    def apply() -> None:
        nonlocal selected
        try:
            selected = parse_candidates(text.get("1.0", "end"))
        except ValueError as error:
            error_text.set(str(error))
            return
        dialog.destroy()

    buttons = ttk.Frame(dialog)
    buttons.pack(pady=(8, 12))
    ttk.Button(buttons, text="Classify", command=apply).pack(side="left", padx=4)
    ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="left", padx=4)
    wait_for_dialog(parent, dialog)
    return selected


class CLIPClassificationTool(ForensicsTool):
    tool_id = "clip_zero_shot_classification"
    title = "Zero-shot classification (CLIP)"
    category = "Set 10"
    description = "Rank user-written candidate descriptions for the open image with CLIP."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        if document.current is None:
            raise ValueError("Open an image before running CLIP classification.")
        source_image = document.current.copy()
        candidates = choose_candidates(parent)
        if candidates is None:
            return None

        dialog = create_dialog(parent, title=self.title)
        dialog.resizable(False, False)
        ttk.Label(dialog, text="Loading CLIP and comparing candidate descriptions...").pack(
            padx=18, pady=18
        )
        dialog.protocol("WM_DELETE_WINDOW", lambda: None)
        dialog.grab_set()
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(classify_image, source_image.copy(), candidates)
        result: ToolResult | None = None
        failure: Exception | None = None

        def finish() -> None:
            nonlocal result, failure
            if future.done():
                try:
                    ranked, device = future.result()
                    result = ToolResult(
                        message=f"CLIP ranked {len(ranked)} candidates for {Path(document.path).name if document.path else 'the open image'}.",
                        image=render_classification_result(source_image, ranked),
                        details={
                            "Top candidate": ranked[0][0],
                            "Device": device,
                            **{label: f"{probability:.1%}" for label, probability in ranked},
                        },
                    )
                except Exception as error:
                    failure = error
                dialog.destroy()
            else:
                dialog.after(100, finish)

        dialog.after(100, finish)
        wait_for_dialog(parent, dialog)
        pool.shutdown(wait=True)
        if failure is not None:
            raise failure
        return result