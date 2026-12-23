"""From-scratch PyTorch Grad-CAM implementation using forward/backward hooks."""

from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class GradCAMResult:
    """Output bundle from a single Grad-CAM pass."""

    heatmap: np.ndarray  # float32 [H, W] normalized to [0, 1]
    overlay_rgb: np.ndarray  # uint8 [H, W, 3] RGB overlay
    side_by_side_rgb: np.ndarray  # uint8 [H, 2*W, 3] RGB original | overlay
    target_class: int
    peak_x: int
    peak_y: int
    activated_area_pct: float
    overlay_base64: str
    side_by_side_base64: str


def encode_rgb_to_base64_png(rgb_image: np.ndarray) -> str:
    """Encode a uint8 RGB numpy image as a raw base64 PNG string."""
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode image to PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def overlay_heatmap(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] heatmap onto an RGB image using OpenCV COLORMAP_JET."""
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    h, w = original_rgb.shape[:2]
    hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.clip(hm_resized * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(original_rgb, 1.0 - alpha_clamped, colored_rgb, alpha_clamped, 0.0)
    return np.clip(blended, 0, 255).astype(np.uint8)


class GradCAM:
    """Compute Grad-CAM attribution maps on a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
            self._activations = output.detach()
            if output.requires_grad:
                output.register_hook(self._save_gradient)

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def close(self) -> None:
        """Remove registered hooks to prevent memory leaks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_rgb: np.ndarray,
        target_class: int | None = None,
        alpha: float = 0.45,
        activation_threshold: float = 0.50,
    ) -> tuple[GradCAMResult, torch.Tensor]:
        """Run forward/backward pass and return GradCAMResult plus output logits."""
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(
                f"Expected input_tensor shape [1, C, H, W], got {tuple(input_tensor.shape)}"
            )

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        x = input_tensor.detach().requires_grad_(True)
        logits = self.model(x)

        if target_class is None:
            target_idx = int(torch.argmax(logits, dim=1).item())
        else:
            target_idx = int(target_class)

        score = logits[0, target_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global average pool gradients over spatial dims [H', W'] -> channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        h, w = original_rgb.shape[:2]
        cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        heatmap = cam.squeeze().cpu().numpy().astype(np.float32)

        hm_min = float(heatmap.min())
        hm_max = float(heatmap.max())
        if hm_max - hm_min > 1e-8:
            heatmap = (heatmap - hm_min) / (hm_max - hm_min)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        heatmap = np.clip(heatmap, 0.0, 1.0)

        peak_flat = int(np.argmax(heatmap))
        peak_y, peak_x = divmod(peak_flat, w)
        activated_area_pct = float((heatmap >= activation_threshold).mean() * 100.0)

        overlay = overlay_heatmap(original_rgb, heatmap, alpha=alpha)
        side_by_side = np.concatenate([original_rgb, overlay], axis=1)

        result = GradCAMResult(
            heatmap=heatmap,
            overlay_rgb=overlay,
            side_by_side_rgb=side_by_side,
            target_class=target_idx,
            peak_x=int(peak_x),
            peak_y=int(peak_y),
            activated_area_pct=round(activated_area_pct, 2),
            overlay_base64=encode_rgb_to_base64_png(overlay),
            side_by_side_base64=encode_rgb_to_base64_png(side_by_side),
        )
        return result, logits.detach()
