"""DLVS3-HST camera intrinsics at the native image resolution."""

# Adapted from Pierre Ancey's FastPose-ViT:
# https://github.com/PierreAncey/FastPose-ViT/blob/eb927feae9b7a015860a2cc0081062e89af6a9db/src/camera.py
# The upstream Camera class credits UrsoNet:
# https://github.com/pedropro/UrsoNet/blob/8e59d9b81dd3805aba1d773bd9b44f1a33745b05/speed.py
#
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


class Camera:
    """Pinhole calibration from the DLVS3-HST _CameraIntrinsicMatrix.json file."""

    width = 1024
    height = 1024

    # DLVS3-HST supplies pixel intrinsics, but no focal length or pixel pitch in metres.
    fwx = fwy = None
    ppx = ppy = None

    fx = 512.0
    fy = 512.0
    cx = 512.0
    cy = 512.0

    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    K_inv = torch.inverse(K)

    # Intrinsics for image coordinates measured from the principal point.
    K_c = torch.tensor([[fx, 0, 0], [0, fy, 0], [0, 0, 1]])
    K_c_inv = torch.inverse(K_c)

    aspect_ratio = width / height
    width_height_product = width * height
    width_height_over_aspect = width_height_product / aspect_ratio
