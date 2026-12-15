"""Independent CPU checks. Run python -m src.validate_losses --help from the repo root."""

import argparse
import importlib.util
import math
import subprocess
from pathlib import Path
from unittest.mock import patch

import torch

from . import losses
from .fastposevit import FastPoseViT, get_rotation_matrix


REVISION = "eb927feae9b7a015860a2cc0081062e89af6a9db"


def check_examples():
    dtype = torch.float64
    u = torch.tensor([[3, 4, 0], [0, 0, 2]], dtype=dtype)
    r = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype).repeat(2, 1, 1)
    columns = torch.tensor([0, 1, 0, -1, 0, 0], dtype=dtype).repeat(2, 1)
    torch.testing.assert_close(losses.rotation_matrix_to_6d(r), columns, atol=0, rtol=0)
    pred = torch.cat((u, columns), dim=1)
    pred[0, 2] += 5
    pred[0, 3:] *= 2
    cases = [
        ("relative_translation", "6d_relative_frobenius", 0.5, 0.5 * math.sqrt(2) / (math.sqrt(2) + 1e-8)),
        ("relative_frobenius", "6d_frobenius", 2.5 / (5 + 1e-8), math.sqrt(2) / 2),
        ("mse", "6d_mse", 25 / 6, 1 / 6),
        ("frobenius", "frobenius", 2.5, 0),
        ("paper_squared", "paper_squared", 12.5, 1),
    ]
    for translation, rotation, lt, lr in cases:
        criterion = losses.PoseLoss(translation, rotation)
        expected = torch.tensor([lt + lr, lt, lr], dtype=dtype)
        for output in (pred, pred.split((3, 6), dim=1)):
            result = torch.stack(criterion(output, u, r))
            torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
        perfect = criterion((u, columns), u, r)
        assert all(value.item() == 0 for value in perfect)
        print(translation, rotation, "total / translation / rotation", result.tolist())

    identity = torch.eye(3, dtype=dtype).expand_as(r)
    assert losses.RotationMatrixFrobeniusLoss()(identity, r).item() == 2
    x = torch.randn(2, 9, dtype=dtype, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: losses.PoseLoss()(z, u, r)[0], (x,))
    print("Combined baseline passed float64 finite-difference gradcheck.")


def check_edges():
    u = torch.zeros(1, 3, dtype=torch.float64)
    pred = torch.tensor([[1., 0., 0.]], dtype=u.dtype)
    baseline = losses.RelativeTranslationLoss()
    assert torch.isnan(baseline(u, u)) and torch.isposinf(baseline(pred, u))
    guarded = losses.RelativeTranslationFrobeniusLoss()(pred, u)
    assert guarded.item() == 1e8
    near = baseline(pred, pred * 1e-12)
    assert math.isclose(near.item(), (1 - 1e-12) / 1e-12, rel_tol=1e-14)
    print("Zero target: primary 0/0=nan, nonzero/0=inf, epsilon variant", guarded.item())
    print("Primary, target norm 1e-12:", near.item())
    target = losses.rotation_matrix_to_6d(torch.eye(3, dtype=u.dtype)[None])
    for v in ([0] * 6, [1, 0, 0, 1, 0, 0]):
        raw = torch.tensor([v], dtype=u.dtype, requires_grad=True)
        loss = losses.RelativeRotation6DFrobeniusLoss()(raw, target)
        loss.backward()
        assert loss > 0 and torch.isfinite(raw.grad).all()
        assert torch.linalg.det(get_rotation_matrix(raw)).item() == 0
        print("Degenerate raw prediction:", v, "loss", loss.item())


def check_reference(root):
    """Load the original loss file and its original src.utils dependency."""
    import src

    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected reference revision {REVISION}, found {revision}")
    spec = importlib.util.spec_from_file_location("reference_losses", root / "src/losses.py")
    reference = importlib.util.module_from_spec(spec)
    with patch.object(src, "__path__", [str(root / "src"), *src.__path__]):
        spec.loader.exec_module(reference)
        from src.utils import rotation_matrix_to_6d as reference_columns

    for dtype in (torch.float32, torch.float64):
        rotations = get_rotation_matrix(torch.randn(7, 6, dtype=dtype))
        columns = losses.rotation_matrix_to_6d(rotations)
        torch.testing.assert_close(columns, reference_columns(rotations), atol=0, rtol=0)
        translations = torch.randn(7, 3, dtype=dtype)
        for cls, target in [
            (losses.RelativeTranslationLoss, translations),
            (losses.RelativeTranslationFrobeniusLoss, translations),
            (losses.TranslationMSELoss, translations),
            (losses.TranslationFrobeniusLoss, translations),
            (losses.RelativeRotation6DFrobeniusLoss, columns),
            (losses.Rotation6DMSELoss, columns),
            (losses.Rotation6DFrobeniusLoss, columns),
            (losses.RotationMatrixFrobeniusLoss, rotations),
        ]:
            p = torch.randn_like(target, requires_grad=True)
            actual = cls()(p, target)
            expected = getattr(reference, cls.__name__)()(p, target)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            grad = torch.autograd.grad(actual, p)[0]
            ref_grad = torch.autograd.grad(expected, p)[0]
            torch.testing.assert_close(grad, ref_grad, rtol=0, atol=0)
        print(dtype, "upstream parity: eight loss values and prediction gradients matched exactly.")


def check_hst(dataset_root, annotation_dir):
    from torch.utils.data import DataLoader, Subset
    from .hst_dataset import HSTDataset

    dataset = HSTDataset(dataset_root, split="test", rotation_format="matrix", annotation_dir=annotation_dir)
    images, translation, rotation, bbox = next(iter(DataLoader(Subset(dataset, [0, 1]), batch_size=2)))
    assert (torch.linalg.vector_norm(translation, dim=1) > 0).all()
    for merged in (True, False):
        torch.manual_seed(42)
        model = FastPoseViT("vit_b_16", 0, 0, 3, 6, no_mlp=True, merge_outputs=merged, pretrained=False)
        result = losses.PoseLoss()(model(images), translation, rotation, bbox)
        assert torch.isfinite(torch.stack(result)).all()
        result[0].backward()
        parameters = list(model.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        heads = model.output.weight.grad.split((3, 6)) if merged else (
            model.translation.weight.grad, model.rotation.weight.grad
        )
        assert all(g.abs().max() > 0 for g in (*heads, model.backbone.conv_proj.weight.grad))
        print("HST merged" if merged else "HST separate", [v.item() for v in result],
              "finite gradient tensors", len(parameters))
        del parameters, heads, model, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Checkout of the pinned official repository")
    parser.add_argument("--dataset-root", type=Path, help="Existing HST split root with images/test")
    parser.add_argument("--annotation-dir", type=Path, help="Converted HST JSONs (default: dataset root)")
    args = parser.parse_args()
    if args.annotation_dir and not args.dataset_root:
        parser.error("--annotation-dir requires --dataset-root")
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    check_examples()
    check_edges()
    if args.reference:
        check_reference(args.reference.resolve())
    if args.dataset_root:
        check_hst(args.dataset_root, args.annotation_dir)


if __name__ == "__main__":
    main()
