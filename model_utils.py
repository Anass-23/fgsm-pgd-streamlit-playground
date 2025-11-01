import requests
from typing import List
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
import streamlit as st

IMAGENET_LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

deprocess = transforms.Compose([
    transforms.Normalize(
        mean=[-m/s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
        std=[1/s for s in IMAGENET_STD]
    ),
    transforms.Lambda(lambda t: torch.clamp(t, 0.0, 1.0)),
])

@st.cache_resource(show_spinner=False)
def load_imagenet_labels() -> List[str]:
    try:
        r = requests.get(IMAGENET_LABELS_URL, timeout=5)
        r.raise_for_status()
        labels = [line.strip() for line in r.text.splitlines()]
        if len(labels) >= 1000:
            return labels
    except Exception:
        pass
    return [f"Class {i}" for i in range(1000)]

@st.cache_resource(show_spinner=False)
def load_model(name: str):
    name = name.lower()
    MODEL_OPTIONS = {
        "resnet18": models.resnet18,
        "mobilenet_v2": models.mobilenet_v2,
        "alexnet": models.alexnet,
    }
    if name not in MODEL_OPTIONS:
        raise ValueError(f"Model {name} not available.")
    model_fn = MODEL_OPTIONS[name]
    model = model_fn(pretrained=True)
    model.eval()
    return model


def pil_to_tensor(img: Image.Image):
    img = img.convert("RGB")
    return preprocess(img).unsqueeze(0)


def tensor_to_pil(t):
    import torch
    t = t.detach().cpu().squeeze(0)
    t = deprocess(t)
    arr = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def topk_predictions(logits: torch.Tensor, labels: List[str], k=5):
    probs = F.softmax(logits, dim=1)
    topk = torch.topk(probs, k=k, dim=1)
    top_probs = topk.values[0].cpu().numpy()
    top_idxs = topk.indices[0].cpu().numpy()
    return [(labels[idx], float(top_probs[i]), int(top_idxs[i])) for i, idx in enumerate(top_idxs)]