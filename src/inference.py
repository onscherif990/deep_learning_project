"""Multi-digit detection and inference for uploaded images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


@dataclass
class DigitPrediction:
    digit: int
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h


# MNIST normalization constants used during training.
NORMALIZE = transforms.Normalize((0.1307,), (0.3081,))

# MNIST digits occupy ~20px inside a 28×28 frame (white digit, black background).
_MNIST_INNER = 20
_MNIST_CANVAS = 28
_MNIST_CENTER = (_MNIST_CANVAS - 1) / 2.0


def _largest_connected_component(binary: np.ndarray) -> np.ndarray:
    """Keep only the largest ink blob (removes stray sketch strokes)."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    # Label 0 is background; pick largest foreground component.
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == largest).astype(np.uint8) * 255
    return mask


def _center_by_mass(patch: np.ndarray) -> np.ndarray:
    """Shift digit so its center of mass sits at the MNIST canvas center."""
    moments = cv2.moments(patch)
    if moments["m00"] <= 0:
        return patch
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    shift_x = int(round(_MNIST_CENTER - cx))
    shift_y = int(round(_MNIST_CENTER - cy))
    matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(
        patch,
        matrix,
        (_MNIST_CANVAS, _MNIST_CANVAS),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def prepare_mnist_input(image: Image.Image | np.ndarray) -> Image.Image:
    """
    Convert arbitrary photos/sketches to MNIST-like 28×28 patches.

    Handles black-on-white uploads, crops to ink bounds, and centers the digit.
    """
    if isinstance(image, Image.Image):
        gray = np.array(image.convert("L"), dtype=np.uint8)
    elif image.ndim == 2:
        gray = image.astype(np.uint8)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Already a MNIST-sized patch (white digit, dark background) from training data.
    if gray.shape == (_MNIST_CANVAS, _MNIST_CANVAS) and float(gray.mean()) < 96:
        return Image.fromarray(gray, mode="L")

    # Denoise sketchy strokes; adaptive threshold handles uneven ink density.
    denoised = cv2.medianBlur(gray, 5)
    denoised = cv2.bilateralFilter(denoised, 7, 50, 50)
    if float(gray.mean()) > 127:
        ink = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            10,
        )
    else:
        _, ink = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Remove pepper noise, then keep a single digit blob.
    ink = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    )
    ink = _largest_connected_component(ink)

    coords = cv2.findNonZero(ink)
    if coords is None:
        return Image.fromarray(np.zeros((_MNIST_CANVAS, _MNIST_CANVAS), dtype=np.uint8), mode="L")

    x, y, w, h = cv2.boundingRect(coords)
    pad = max(4, int(0.25 * max(w, h)))
    y0 = max(y - pad, 0)
    x0 = max(x - pad, 0)
    y1 = min(y + h + pad, gray.shape[0])
    x1 = min(x + w + pad, gray.shape[1])
    crop = ink[y0:y1, x0:x1]

    side = max(crop.shape[0], crop.shape[1])
    square = np.zeros((side, side), dtype=np.uint8)
    dy = (side - crop.shape[0]) // 2
    dx = (side - crop.shape[1]) // 2
    square[dy : dy + crop.shape[0], dx : dx + crop.shape[1]] = crop

    resized = cv2.resize(square, (_MNIST_INNER, _MNIST_INNER), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((_MNIST_CANVAS, _MNIST_CANVAS), dtype=np.uint8)
    offset = (_MNIST_CANVAS - _MNIST_INNER) // 2
    canvas[offset : offset + _MNIST_INNER, offset : offset + _MNIST_INNER] = resized
    canvas = _center_by_mass(canvas)

    # Light stroke fill only for very thin ink (avoids merging 8's two loops).
    ink_ratio = float(np.count_nonzero(canvas)) / canvas.size
    if ink_ratio < 0.12:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        canvas = cv2.dilate(canvas, kernel, iterations=1)

    return Image.fromarray(canvas, mode="L")


_TENSORIZE = transforms.Compose([transforms.ToTensor(), NORMALIZE])

PREPROCESS = transforms.Compose(
    [
        transforms.Lambda(prepare_mnist_input),
        transforms.ToTensor(),
        NORMALIZE,
    ]
)


def load_model(checkpoint_path: str | Path, model: nn.Module, device: str) -> nn.Module:
    """Load weights from a training checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _predict_tensor(model: nn.Module, tensor: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        logits = model(tensor)
        return torch.softmax(logits, dim=1).cpu().numpy()[0]


def predict_single(
    image: Image.Image | np.ndarray,
    model: nn.Module,
    device: str,
    *,
    use_tta: bool = True,
) -> tuple[int, np.ndarray]:
    """Predict one digit from a cropped or full single-digit image."""
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            image = Image.fromarray(image.astype(np.uint8), mode="L")
        else:
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    pil = image.convert("L") if isinstance(image, Image.Image) else image
    variants: list[Image.Image] = [prepare_mnist_input(pil)]

    if use_tta:
        arr = np.array(pil.convert("L"), dtype=np.uint8)
        for angle in (-12.0, 12.0):
            center = (arr.shape[1] / 2.0, arr.shape[0] / 2.0)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                arr,
                matrix,
                (arr.shape[1], arr.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255 if float(arr.mean()) > 127 else 0,
            )
            variants.append(prepare_mnist_input(rotated))

    probs_acc = np.zeros(10, dtype=np.float64)
    for variant in variants:
        tensor = _TENSORIZE(variant)
        probs_acc += _predict_tensor(model, tensor.unsqueeze(0).to(device))

    probs = (probs_acc / len(variants)).astype(np.float32)
    return int(probs.argmax()), probs


def _preprocess_for_contours(image_bgr: np.ndarray) -> np.ndarray:
    """Convert image to binary map suitable for contour-based digit segmentation."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    return cleaned


def segment_digits(image_bgr: np.ndarray, min_area: int = 80) -> list[tuple[int, int, int, int]]:
    """
    Detect digit bounding boxes using contour analysis.
    Returns boxes sorted left-to-right.
    """
    binary = _preprocess_for_contours(image_bgr)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = binary.shape
    boxes: list[tuple[int, int, int, int]] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect = h / max(w, 1)

        # Heuristic filters to keep digit-like regions.
        if area < min_area or area > 0.5 * h_img * w_img:
            continue
        if aspect < 0.3 or aspect > 5.0:
            continue
        if w < 5 or h < 8:
            continue

        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])
    return boxes


def predict_multi_digit(
    image: Image.Image | np.ndarray,
    model: nn.Module,
    device: str,
) -> list[DigitPrediction]:
    """
    Detect and classify all digits in an image.
    Falls back to single-digit prediction if no contours are found.
    """
    if isinstance(image, Image.Image):
        image_bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    boxes = segment_digits(image_bgr)
    predictions: list[DigitPrediction] = []

    if not boxes:
        digit, probs = predict_single(image, model, device)
        h, w = image_bgr.shape[:2]
        predictions.append(
            DigitPrediction(digit=digit, confidence=float(probs[digit]), bbox=(0, 0, w, h))
        )
        return predictions

    for x, y, w, h in boxes:
        pad = 4
        crop = image_bgr[max(y - pad, 0) : y + h + pad, max(x - pad, 0) : x + w + pad]
        digit, probs = predict_single(crop, model, device)
        predictions.append(
            DigitPrediction(digit=digit, confidence=float(probs[digit]), bbox=(x, y, w, h))
        )

    return predictions


def draw_predictions(image_bgr: np.ndarray, predictions: list[DigitPrediction]) -> np.ndarray:
    """Draw bounding boxes and labels on the image."""
    output = image_bgr.copy()
    for pred in predictions:
        x, y, w, h = pred.bbox
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 200, 0), 2)
        label = f"{pred.digit} ({pred.confidence:.2f})"
        cv2.putText(output, label, (x, max(y - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    return output
