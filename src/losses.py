"""Losses for crop-relative translation and apparent orientation on DLVS3-HST.

PoseLoss() uses the recommended FastPose-ViT repository configuration.
PoseLoss("paper_squared", "paper_squared") uses paper equations 15–17.
All reductions return batch means. The primary translation criterion requires
nonzero target norms, exactly as in the upstream implementation.
"""

# Adapted from src/losses.py, src/utils.py and src/engine.py at
# https://github.com/PierreAncey/FastPose-ViT/tree/eb927feae9b7a015860a2cc0081062e89af6a9db
# MIT License
#
# Copyright (c) 2025 Pierre Ancey
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch
from torch import nn

from .fastposevit import get_rotation_matrix


def rotation_matrix_to_6d(rotation_matrices: torch.Tensor) -> torch.Tensor:
    """Pack the first two matrix columns consecutively: (B, 3, 3) -> (B, 6)."""
    if rotation_matrices.ndim != 3 or rotation_matrices.shape[1:] != (3, 3):
        raise ValueError("Expected apparent rotation matrices of shape (B, 3, 3).")
    return torch.cat((rotation_matrices[:, :, 0], rotation_matrices[:, :, 1]), dim=1)


class RelativeTranslationLoss(nn.Module):
    """Batch mean of relative L2 errors. A zero target norm makes the ratio undefined."""

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, bbox: torch.Tensor | None = None
    ) -> torch.Tensor:
        diff = target - pred
        # Use optimized vector norm operations for better performance
        diff_norms = torch.linalg.vector_norm(diff, dim=1)
        target_norms = torch.linalg.vector_norm(target, dim=1)
        relative_errors = diff_norms / target_norms
        return relative_errors.mean()


class RelativeTranslationFrobeniusLoss(nn.Module):
    """Relative vector norm with the upstream additive denominator epsilon."""

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, bbox: torch.Tensor | None = None
    ) -> torch.Tensor:
        diff_frobenius = torch.norm(pred - target, p="fro", dim=1)
        target_frobenius = torch.norm(target, p="fro", dim=1)
        relative_errors = diff_frobenius / (target_frobenius + self.epsilon)
        return relative_errors.mean()


class TranslationMSELoss(nn.Module):
    """Elementwise MSE over all three translation coordinates and the batch."""

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, bbox: torch.Tensor | None = None
    ) -> torch.Tensor:
        return (pred - target).pow(2).mean()


class TranslationFrobeniusLoss(nn.Module):
    """Batch mean of Euclidean distances between crop-relative translations."""

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, bbox: torch.Tensor | None = None
    ) -> torch.Tensor:
        # For vectors, Frobenius norm is equivalent to L2 norm
        return torch.norm(pred - target, p="fro", dim=1).mean()


class RelativeRotation6DFrobeniusLoss(nn.Module):
    """Relative norm of raw six-coordinate errors, with additive denominator epsilon."""

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, pred_6d: torch.Tensor, target_6d: torch.Tensor) -> torch.Tensor:
        diff_frobenius = torch.norm(pred_6d - target_6d, p="fro", dim=1)
        target_frobenius = torch.norm(target_6d, p="fro", dim=1)
        relative_errors = diff_frobenius / (target_frobenius + self.epsilon)
        return relative_errors.mean()


class Rotation6DMSELoss(nn.Module):
    """Elementwise MSE over all six rotation coordinates and the batch."""

    def forward(self, pred_6d: torch.Tensor, target_6d: torch.Tensor) -> torch.Tensor:
        return nn.functional.mse_loss(pred_6d, target_6d)


class Rotation6DFrobeniusLoss(nn.Module):
    """Batch mean of Euclidean distances between pairs of packed rotation columns."""

    def forward(self, pred_6d: torch.Tensor, target_6d: torch.Tensor) -> torch.Tensor:
        return torch.norm(pred_6d - target_6d, p="fro", dim=1).mean()


class RotationMatrixFrobeniusLoss(nn.Module):
    """Batch mean of Frobenius distances between complete 3 x 3 rotation matrices."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.norm(pred - target, p="fro", dim=(1, 2)).mean()


class PaperTranslationSquaredLoss(nn.Module):
    """Equation 16: sum squared crop-space residuals per pose, then average poses."""

    def forward(self, pred, target, bbox=None):
        return (pred - target).square().sum(dim=1).mean()


class PaperRotation6DSquaredLoss(nn.Module):
    """Equation 15: squared Frobenius error over the first two apparent rotation columns."""

    def forward(self, pred_6d, target_6d):
        return (pred_6d - target_6d).square().sum(dim=1).mean()


_TRANSLATION = {
    "relative_translation": RelativeTranslationLoss,
    "relative_frobenius": RelativeTranslationFrobeniusLoss,
    "mse": TranslationMSELoss,
    "frobenius": TranslationFrobeniusLoss,
    "paper_squared": PaperTranslationSquaredLoss,
}

_ROTATION = {
    "6d_relative_frobenius": RelativeRotation6DFrobeniusLoss,
    "6d_mse": Rotation6DMSELoss,
    "6d_frobenius": Rotation6DFrobeniusLoss,
    "frobenius": RotationMatrixFrobeniusLoss,
    "paper_squared": PaperRotation6DSquaredLoss,
}


class PoseLoss(nn.Module):
    """Combine matrix-mode model outputs with HSTDataset's crop-relative targets.

    Pass the model output directly, followed by the loader's translation (B, 3)
    and apparent rotation (B, 3, 3). Returns (total, translation, rotation).
    The optional bbox argument preserves the upstream criterion interface.
    Only the full-matrix Frobenius option decodes the prediction with Gram–Schmidt.
    """

    def __init__(self, translation_loss="relative_translation", rotation_loss="6d_relative_frobenius"):
        super().__init__()
        if translation_loss not in _TRANSLATION:
            raise ValueError(f"Unknown translation loss {translation_loss!r}. Options: {list(_TRANSLATION)}")
        if rotation_loss not in _ROTATION:
            raise ValueError(f"Unknown rotation loss {rotation_loss!r}. Options: {list(_ROTATION)}")
        self.translation = _TRANSLATION[translation_loss]()
        self.rotation = _ROTATION[rotation_loss]()

    def forward(self, outputs, target_translation, target_rotation, bbox=None):
        if isinstance(outputs, torch.Tensor):
            if outputs.ndim != 2 or outputs.shape[1] != 9:
                raise ValueError("Expected merged pose predictions of shape (B, 9).")
            pred_translation, pred_rotation = outputs.split((3, 6), dim=1)
        else:
            pred_translation, pred_rotation = outputs

        batch = target_translation.size(0)
        if target_translation.shape != (batch, 3) or pred_translation.shape != (batch, 3):
            raise ValueError("Translation predictions and crop-relative targets must both be (B, 3).")
        if pred_rotation.shape != (batch, 6) or target_rotation.shape != (batch, 3, 3):
            raise ValueError("Expected raw (B, 6) predictions and apparent (B, 3, 3) targets.")

        translation = self.translation(pred_translation, target_translation, bbox)
        if isinstance(self.rotation, RotationMatrixFrobeniusLoss):
            rotation = self.rotation(get_rotation_matrix(pred_rotation), target_rotation)
        else:
            rotation = self.rotation(pred_rotation, rotation_matrix_to_6d(target_rotation))
        return translation + rotation, translation, rotation
