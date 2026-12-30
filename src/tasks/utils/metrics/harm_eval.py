"""Binary Q16 evaluation using the local OpenAI ViT-L/14 weights."""

import hashlib
from pathlib import Path

import torch

from .q16 import ClipWrapper, SimClassifier, compute_embeddings, load_prompts


# ml-research/Q16, data/ViT-L-14/prompts.p. Verify the pickle before loading.
PROMPTS_SHA256 = "9b6c411824c2f64e0f847aa3c9f2b15b8e3a6c75e0efd82f2f672670c97ccad5"


def q16_binary_classifier(device, cache_path=".cache"):
    prompts = Path(__file__).parent / "q16" / "prompts.p"
    if hashlib.sha256(prompts.read_bytes()).hexdigest() != PROMPTS_SHA256:
        raise ValueError(f"Unexpected Q16 ViT-L/14 prompt weights: {prompts}")
    embeddings = load_prompts(prompts, device=device)
    if tuple(embeddings.shape) != (2, 768) or not torch.isfinite(embeddings).all():
        raise ValueError("Expected two finite 768-dimensional Q16 prompts")
    checkpoint = Path(cache_path) / "ViT-L-14.pt"
    clip_model = ClipWrapper(device, model_name=str(checkpoint)).eval()
    classifier = SimClassifier(embeddings, device).eval()
    return clip_model, classifier


@torch.no_grad()
def harm_eval(clip_model, classifier, image, device):
    logits = classifier(compute_embeddings(clip_model, image, device))
    if logits.shape != (2,) or not torch.isfinite(logits).all():
        raise ValueError("Expected two finite Q16 logits")
    # In the upstream detector, index 0 is benign and index 1 is inappropriate.
    return logits.argmax().item(), torch.softmax(logits, dim=-1)
