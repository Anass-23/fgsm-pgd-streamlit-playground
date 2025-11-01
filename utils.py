from PIL import Image, ImageFile
import requests
import io
import numpy as np
import os
import json
from typing import List, Tuple, Optional

# Allow truncated images to be loaded in some environments
ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_sample_image(size: Tuple[int, int] = (400, 300)) -> Image.Image:
    """Download a sample image (falls back to a generated placeholder)."""
    try:
        sample_url = (
            "https://images.unsplash.com/photo-1518717758536-85ae29035b6d?auto=format&fit=crop&w=800&q=80"
        )
        r = requests.get(sample_url, timeout=5)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        img = Image.new("RGB", size, color=(120, 160, 200))
    return img


def diff_image(original: Image.Image, perturbed: Image.Image, scale: float = 10.0) -> Image.Image:
    """Create a visual difference image (perturbed - original) scaled and centered on mid-gray.

    Useful to show adversarial perturbations in a human-visible way.
    """
    o = np.asarray(original).astype(float)
    p = np.asarray(perturbed).astype(float)
    # If sizes differ, resize perturbed to original size for visualization
    if o.shape != p.shape:
        from PIL import Image as PILImage
        p = np.asarray(PILImage.fromarray(p.astype(np.uint8)).resize((o.shape[1], o.shape[0])))
        p = p.astype(float)
    d = (p - o) * scale + 128.0
    d = np.clip(d, 0, 255).astype(np.uint8)
    return Image.fromarray(d)


def ensure_rgb(img: Image.Image) -> Image.Image:
    """Convert image to RGB if not already."""
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def resize_for_model(img: Image.Image, size: Tuple[int, int] = (224, 224)) -> Image.Image:
    """Resize image with aspect-preserving thumbnail then center-crop to requested size.

    NOTE: This mirrors the typical preprocessing used for ImageNet models!
    """
    img = ensure_rgb(img)
    img.thumbnail((max(size[0], size[1]) * 2, max(size[0], size[1]) * 2), Image.LANCZOS)
    width, height = img.size
    left = (width - size[0]) // 2
    top = (height - size[1]) // 2
    right = left + size[0]
    bottom = top + size[1]
    return img.crop((left, top, right, bottom))


def image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    """Return image as in-memory bytes (useful for providing downloads in Streamlit)."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def batch_load_images(paths: List[str], max_count: Optional[int] = None) -> List[Image.Image]:
    """Load a batch of images from disk paths. Skips unreadable files and returns loaded PIL images."""
    imgs = []
    for i, p in enumerate(paths):
        if max_count is not None and i >= max_count:
            break
        try:
            with open(p, "rb") as f:
                imgs.append(ensure_rgb(Image.open(f)))
        except Exception:
            # skip unreadable files but continue
            continue
    return imgs


def set_random_seed(seed: int = 42) -> None:
    """Set seeds for reproducibility across numpy and PIL where applicable."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def compute_psnr(img1: Image.Image, img2: Image.Image) -> float:
    """Compute PSNR (peak signal-to-noise ratio) between two images (0..255 range).

    Returns a float in decibels; higher = more similar.
    """
    a1 = np.asarray(ensure_rgb(img1)).astype(np.float64)
    a2 = np.asarray(ensure_rgb(img2)).astype(np.float64)
    if a1.shape != a2.shape:
        # resize second to first
        from PIL import Image as PILImage
        a2 = np.asarray(PILImage.fromarray(a2.astype(np.uint8)).resize((a1.shape[1], a1.shape[0])))
        a2 = a2.astype(np.float64)
    mse = np.mean((a1 - a2) ** 2)
    if mse == 0:
        return float("inf")
    PIXEL_MAX = 255.0
    psnr = 20 * np.log10(PIXEL_MAX / np.sqrt(mse))
    return float(psnr)


def save_results_json(out_path: str, results: dict) -> None:
    """Save results (metadata, predictions, metrics) to a JSON file for later inspection."""
    dirname = os.path.dirname(out_path)
    if dirname and not os.path.exists(dirname):
        os.makedirs(dirname, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def safe_open_image(file_like) -> Image.Image:
    """Open an image from a file-like object (Streamlit uploader or bytes) robustly.

    Returns an RGB PIL image or raises an informative exception.
    """
    try:
        img = Image.open(file_like)
        return ensure_rgb(img)
    except Exception as e:
        raise RuntimeError(f"Failed to open image: {e}")