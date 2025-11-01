import torch
import torch.nn.functional as F
from typing import Optional
from model_utils import IMAGENET_MEAN, IMAGENET_STD

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_norm_bounds():
    mins = torch.tensor([(0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)], device=DEVICE).view(1,3,1,1)
    maxs = torch.tensor([(1 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)], device=DEVICE).view(1,3,1,1)
    return mins, maxs


def fgsm_attack(model: torch.nn.Module, x: torch.Tensor, epsilon: float) -> torch.Tensor:
    """
    Untargeted FGSM: maximize loss on current prediction (single-step).
    x is expected on DEVICE and already normalized.
    """
    # ensure x on device
    x_adv = x.clone().detach().to(DEVICE).requires_grad_(True)

    # forward
    model.zero_grad()
    logits = model(x_adv)
    pred_label = logits.argmax(dim=1)

    # single backward -> get gradiedt!!!
    loss = F.cross_entropy(logits, pred_label)
    loss.backward()

    # read gradient and update
    grad = x_adv.grad.detach()
    sign_grad = grad.sign()

    x_adv = x_adv + epsilon * sign_grad

    # clamp to valid normalized range
    mins, maxs = _get_norm_bounds()
    x_adv = torch.max(torch.min(x_adv, maxs), mins)

    return x_adv.detach()


def pgd_attack(model, x, epsilon, steps=10, step_size=None) -> torch.Tensor:
    """
    Untargeted PGD (projected gradient descent) attack.
    - epsilon: max perturbation
    - steps: number of iterations
    - step_size: step per iteration
    """
    if step_size is None:
        # heuristic: a fraction of epsilon
        step_size = max(epsilon / float(steps) * 1.5, 1e-6)

    x0 = x.clone().detach().to(DEVICE)           # original (center of epsilon-ball)
    x_adv = x0.clone().detach().requires_grad_(True)

    mins, maxs = _get_norm_bounds()

    for _ in range(steps):
        model.zero_grad()
        if x_adv.grad is not None:
            # zero previous gradients on the tensor itself
            x_adv.grad.zero_()

        logits = model(x_adv)
        pred = logits.argmax(dim=1)
        loss = F.cross_entropy(logits, pred)

        # single backward -> read gradient
        loss.backward()
        grad = x_adv.grad.detach()
        sign_grad = grad.sign()

        # untargeted: move in gradient direction to increase loss on predicted class
        x_adv = x_adv + step_size * sign_grad

        # project back to L-inf epsilon-ball around x0 and clamp to normalized pixel bounds
        eta = torch.clamp(x_adv - x0, min=-epsilon, max=epsilon)
        x_adv = torch.max(torch.min(x0 + eta, maxs), mins)

        # detach for next iteration and allow gradients again
        x_adv = x_adv.detach().requires_grad_(True)

    return x_adv.detach()


def compute_saliency_map(model, x):
    """
    Returns a grayscale PIL image of L1 norm of gradients w.r.t. input.
    Do a single backward pass
    """
    xg = x.clone().detach().to(DEVICE).requires_grad_(True)
    model.zero_grad()

    logits = model(xg)
    # pick the top scoring logit (so backward has a scalar)
    score = logits.max(1)[0]
    score.backward()

    grad = xg.grad.detach().cpu().squeeze(0)
    sal = grad.abs().sum(0).numpy()
    # normalize 0..255
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-12)
    sal = (sal * 255).astype("uint8")
    from PIL import Image
    return Image.fromarray(sal)