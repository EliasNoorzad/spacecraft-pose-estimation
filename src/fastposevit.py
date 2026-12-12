"""FastPose-ViT pose regression for DLVS3-HST crops. See VIT_MODELS for input sizes."""

# Adapted from https://github.com/PierreAncey/FastPose-ViT/blob/eb927feae9b7a015860a2cc0081062e89af6a9db/src/models.py
# Rotation decoding from the same revision of src/utils.py.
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

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import convnext_base, ConvNeXt_Base_Weights

from .vit_models import (
    vit_b_16,
    vit_b_32,
    vit_l_16,
    vit_l_32,
    vit_h_14,
    ViT_B_16_Weights,
    ViT_B_32_Weights,
    ViT_L_16_Weights,
    ViT_L_32_Weights,
    ViT_H_14_Weights,
)

# Backbone factory, pretrained weights, feature width and HSTDataset.img_size (H, W).
VIT_MODELS = {
    # ViT models
    "vit_b_16": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1, 768, (224, 224)),
    "vit_b_16_no_weights": (vit_b_16, None, 768, (224, 224)),
    "vit_b_16_384": (vit_b_16, ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1, 768, (384, 384)),
    "vit_b_16_384_no_weights": (vit_b_16, None, 768, (384, 384)),
    "vit_b_32": (vit_b_32, ViT_B_32_Weights.IMAGENET1K_V1, 768, (224, 224)),
    "vit_l_16": (vit_l_16, ViT_L_16_Weights.IMAGENET1K_SWAG_LINEAR_V1, 1024, (224, 224)),
    "vit_l_16_512": (vit_l_16, ViT_L_16_Weights.IMAGENET1K_SWAG_E2E_V1, 1024, (512, 512)),
    "vit_l_32": (vit_l_32, ViT_L_32_Weights.IMAGENET1K_V1, 1024, (224, 224)),
    "vit_h_14": (vit_h_14, ViT_H_14_Weights.IMAGENET1K_SWAG_LINEAR_V1, 1280, (224, 224)),
    "vit_h_14_518": (vit_h_14, ViT_H_14_Weights.IMAGENET1K_SWAG_E2E_V1, 1280, (518, 518)),
    # ConvNeXt models
    "convnext_base": (convnext_base, ConvNeXt_Base_Weights.IMAGENET1K_V1, 1024, (224, 224)),
}

SUPPORTED_VIT_MODELS = list(VIT_MODELS)


class MLPWithProjection(nn.Module):
    """
    MLP with a linear projection layer at the end, with optional normalization and dropout
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: list[int],
        activation_function: nn.Module,
        out_channels: int,
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
        use_residual: bool = True,
    ):
        """
        Initialize the MLP with projection layer

        Args:
            in_channels (int): Number of input channels
            hidden_channels (list): List of hidden layer dimensions
            activation_function (nn.Module): Activation function to use
            out_channels (int): Number of output channels
            use_layer_norm (bool): Whether to use layer normalization after each hidden layer
            dropout_rate (float): Dropout rate (0.0 means no dropout)
            use_residual (bool): Whether to use residual connections
        """
        super().__init__()
        self.use_residual = use_residual

        # Build custom MLP with normalization and dropout support
        layers = []
        prev_dim = in_channels

        for hidden_dim in hidden_channels:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(activation_function())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.projection = nn.Linear(hidden_channels[-1], out_channels)

        # Residual connection projection if dimensions don't match
        if self.use_residual and in_channels != out_channels:
            self.residual_proj = nn.Linear(in_channels, out_channels)
        else:
            self.residual_proj = None

        # Optimized initialization
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass through MLP with optional residual connection.

        Args:
            x: Input tensor of shape (batch_size, in_channels).

        Returns:
            Output tensor of shape (batch_size, out_channels).
        """
        if self.use_residual:
            residual = x

        x = self.mlp(x)
        x = self.projection(x)

        if self.use_residual:
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)
            x = x + residual

        return x

    def _initialize_weights(self) -> None:
        """Initialize weights optimized for pose estimation MLPs."""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                # He initialization for ReLU activations
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Smaller initialization for final projection to improve training stability
        nn.init.normal_(self.projection.weight, mean=0.0, std=0.01)
        if self.projection.bias is not None:
            nn.init.zeros_(self.projection.bias)

        # Identity-like initialization for residual projection
        if self.residual_proj is not None:
            nn.init.kaiming_normal_(
                self.residual_proj.weight, mode="fan_in", nonlinearity="linear"
            )
            if self.residual_proj.bias is not None:
                nn.init.zeros_(self.residual_proj.bias)


class FastPoseViT(nn.Module):
    """
    Regress crop-relative pose from ImageNet-normalized RGB images using the selected backbone.
    """

    def __init__(
        self,
        vit_model: str,
        num_hidden_layers: int,
        hidden_layer_dim: int,
        out_dim_translation: int,
        out_dim_rotation: int,
        vit_weights: str | None = None,
        merge_outputs: bool = False,
        nb_class_tokens: int = 1,
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
        use_residual: bool = True,
        no_mlp: bool = False,
        *,
        pretrained: bool = True,
    ):
        """
        Model initialization

        Args:
            vit_model (str): Backbone model name (ViT or ConvNeXt variant)
            num_hidden_layers (int): Number of hidden layers in the MLPs
            hidden_layer_dim (int): Dimension of hidden layers in the MLPs
            out_dim_translation (int): Dimension of the output for translation
            out_dim_rotation (int): Dimension of the output for rotation
            vit_weights (str, optional): Local backbone state dict. Takes priority over the catalog.
            pretrained (bool): Load catalog weights if available. False skips automatic downloads.
                The *_no_weights aliases also skip catalog weights.
            merge_outputs (bool, optional): Whether to merge translation and rotation MLP heads. Defaults to False.
            nb_class_tokens (int, optional): Number of class tokens (ViT only, ignored for ConvNeXt). Defaults to 1.
            use_layer_norm (bool, optional): Whether to use layer normalization in MLPs. Defaults to False.
            dropout_rate (float, optional): Dropout rate for MLPs. Defaults to 0.0.
            use_residual (bool, optional): Whether to use residual connections in MLPs. Defaults to True.
            no_mlp (bool, optional): Whether to skip MLP layers and use direct projection only. Defaults to False.
        """
        super().__init__()

        if not no_mlp and (num_hidden_layers < 1 or hidden_layer_dim < 1):
            raise ValueError("MLP heads require a positive hidden layer count and width.")
        if nb_class_tokens < 1:
            raise ValueError("At least one class token is required.")

        if vit_model not in VIT_MODELS:
            raise ValueError(
                f"Unsupported model: {vit_model}. Choose from {list(VIT_MODELS.keys())}"
            )

        # Determine backbone type
        self.backbone_type = "convnext" if vit_model.startswith("convnext") else "vit"

        model_func, default_weights, backbone_output_dim, img_size = VIT_MODELS[vit_model]

        if not pretrained:
            default_weights = None

        if self.backbone_type == "vit":
            # Multiply output_dim by the number of class tokens for ViT
            backbone_output_dim *= nb_class_tokens

            # Load Vision Transformer
            self.backbone = model_func(
                weights=None,
                nb_class_tokens=nb_class_tokens,
                image_size=img_size[0],
                dropout=dropout_rate,
                attention_dropout=dropout_rate,
            )

            if not vit_weights and default_weights is None:
                for name, param in self.backbone.named_parameters():
                    if "weight" in name and param.dim() >= 2:
                        nn.init.xavier_uniform_(param)
                    elif "bias" in name and param.dim() == 1:
                        nn.init.zeros_(param)

            # Remove classification head
            self.backbone.heads = nn.Identity()

        else:  # ConvNeXt
            if nb_class_tokens > 1:
                warnings.warn(
                    f"nb_class_tokens={nb_class_tokens} is ignored for ConvNeXt backbone "
                    "(only applicable to ViT models)"
                )

            self.backbone = model_func(weights=None)

            # Remove classification head, keep only feature extractor
            self.backbone.classifier = nn.Identity()

            # Global average pooling to convert feature maps to feature vector
            self.gap = nn.AdaptiveAvgPool2d(1)

        if vit_weights:
            state = torch.load(vit_weights, map_location="cpu", weights_only=True)
            self._load_backbone(state)
        elif default_weights is not None:
            self._load_backbone(default_weights.get_state_dict(progress=True, check_hash=True))

        # Add translation and rotation heads
        self.merge_outputs = merge_outputs
        self.no_mlp = no_mlp

        def make_head(width: int) -> nn.Module:
            if no_mlp:
                return nn.Linear(backbone_output_dim, width)
            return MLPWithProjection(
                backbone_output_dim,
                [hidden_layer_dim] * num_hidden_layers,
                nn.ReLU,
                width,
                use_layer_norm=use_layer_norm,
                dropout_rate=dropout_rate,
                use_residual=use_residual,
            )

        if merge_outputs:
            self.output = make_head(out_dim_translation + out_dim_rotation)
        else:
            self.translation = make_head(out_dim_translation)
            self.rotation = make_head(out_dim_rotation)

    def _load_backbone(self, state: dict) -> None:
        """Load a feature extractor or classifier checkpoint, matching all feature weights strictly."""
        head_prefix = "heads." if self.backbone_type == "vit" else "classifier."
        state = {key: value for key, value in state.items() if not key.startswith(head_prefix)}
        if self.backbone_type == "vit":
            tokens = state["class_token"]
            old_count = tokens.shape[1]
            new_count = self.backbone.nb_class_tokens
            if old_count != new_count:
                # Keep learned token prefixes and all patch positions in their original order.
                positions = state["encoder.pos_embedding"]

                def resize_tokens(values: torch.Tensor) -> torch.Tensor:
                    if new_count <= old_count:
                        return values[:, :new_count]
                    extra = values.new_empty(1, new_count - old_count, values.shape[-1])
                    nn.init.xavier_uniform_(extra)
                    return torch.cat((values, extra), dim=1)

                state["class_token"] = resize_tokens(tokens)
                state["encoder.pos_embedding"] = torch.cat(
                    (resize_tokens(positions[:, :old_count]), positions[:, old_count:]), dim=1
                )
        self.backbone.load_state_dict(state, strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the model

        Args:
            x (torch.Tensor): Input image tensor

        Returns:
            A merged (B, T+R) tensor, translation first, or a pair ((B, T), (B, R)).
            For HST use T=3 and R=6 (two raw matrix columns) or R=4 (raw wxyz).
        """
        if self.backbone_type == "vit":
            x = self.backbone(x)
        else:  # ConvNeXt
            x = self.backbone.features(x)  # [batch, channels, H, W]
            x = self.gap(x)  # [batch, channels, 1, 1]
            x = x.flatten(1)  # [batch, channels]

        if self.merge_outputs:
            return self.output(x)
        else:
            return self.translation(x), self.rotation(x)

    def load_from_pretrained(self, path: str) -> None:
        """
        Load model weights from a pretrained model

        Args:
            path (str): Path to the pretrained model weights

        Returns:
            None
        """
        state_dict = torch.load(path, map_location="cpu", weights_only=True)

        # Check if loading full FastPoseViT model state dict
        if "backbone.class_token" in state_dict or "backbone.features.0.0.weight" in state_dict:
            self.load_state_dict(state_dict)
        # Legacy support: loading old model with "vit." prefix
        elif "vit.class_token" in state_dict:
            # Rename vit.* keys to backbone.*
            new_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith("vit."):
                    new_key = "backbone." + key[4:]
                    new_state_dict[new_key] = value
                else:
                    new_state_dict[key] = value
            self.load_state_dict(new_state_dict)
        # If loading only backbone state dict (ViT or ConvNeXt)
        else:
            self._load_backbone(state_dict)

    def save(self, path: str) -> None:
        """
        Save the model weights

        Args:
            path (str): Path to save the model weights

        Returns:
            None
        """
        torch.save(self.state_dict(), path)


def get_rotation_matrix(x: torch.Tensor) -> torch.Tensor:
    """Decode (B, 6) apparent-rotation predictions into (B, 3, 3) matrices.

    The two triples represent the first two columns, in order. As in the
    upstream Gram-Schmidt decoder, a proper rotation requires noncollinear,
    nonzero input directions. Forward returns the raw values for all heads.
    """
    if x.ndim != 2 or x.shape[1] != 6:
        raise ValueError("Expected a batch of 6D rotation predictions with shape (B, 6).")
    first = F.normalize(x[:, :3], dim=1, eps=1e-8)
    second = x[:, 3:]
    second = second - (second * first).sum(dim=1, keepdim=True) * first
    second = F.normalize(second, dim=1, eps=1e-8)
    return torch.stack((first, second, torch.cross(first, second, dim=1)), dim=2)
