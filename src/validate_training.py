"""Run CPU checks with --reference <pinned checkout>. Optional --dataset-root and
--annotation-dir exercise a pretrained ViT on two train and three val images.
"""
import argparse
import copy
import importlib.util
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import DataLoader, Subset, TensorDataset

from . import train_fastposevit as train
from .fastposevit import FastPoseViT
from .losses import PoseLoss
from .optimizer import build_optimizer
from .scheduler import CosineWarmRestarts

REVISION = "eb927feae9b7a015860a2cc0081062e89af6a9db"
CPU = torch.device("cpu")


def reference_module(root, name):
    spec = importlib.util.spec_from_file_location("reference_" + name, root / "src" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_optimizer(root):
    ref = reference_module(root, "optimizer")
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.Flatten(), torch.nn.Linear(4, 9))
    model.register_parameter("tokens", torch.nn.Parameter(torch.randn(1, 2, 8)))
    model.register_parameter("frozen", torch.nn.Parameter(torch.ones(2), requires_grad=False))
    other = copy.deepcopy(model)
    optimizer = build_optimizer(model, "muon", 2e-4)
    reference = ref.SingleDeviceMuonWithAuxAdam([
        dict(params=[p for p in other.parameters() if p.requires_grad and (p.ndim >= 2) == matrix],
             use_muon=matrix, lr=2e-4 if matrix else 2e-5) for matrix in (True, False)])
    grouped = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(grouped) == len(set(grouped)) and set(grouped) == {id(p) for p in model.parameters() if p.requires_grad}
    assert all((p.ndim >= 2) == g["use_muon"] for g in optimizer.param_groups for p in g["params"])
    initial = model.tokens.detach().clone()
    for step in range(5):
        for p, q in zip(model.parameters(), other.parameters()):
            if p.requires_grad:
                p.grad = torch.randn_like(p)
                q.grad = p.grad.clone()
        optimizer.step()
        reference.step()
        for p, q in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
            assert torch.isfinite(p).all()
        if step == 1:
            state = copy.deepcopy(optimizer.state_dict())
            optimizer = build_optimizer(model, "muon", 2e-4)
            optimizer.load_state_dict(state)
    assert not torch.equal(initial, model.tokens)
    print("Five Muon/Adam steps including state restoration: maximum parameter difference 0.")

    sched_ref = reference_module(root, "scheduler").CosineAnnealingWithWarmRestarts
    reference_lrs = sched_ref.compute_all_lrs(2e-4, 2e-6, 311 * 3, 10, 2, 3)
    optimizer = build_optimizer(torch.nn.Linear(2, 2), "muon", 2e-4)
    scheduler = CosineWarmRestarts(optimizer, 2e-4, 2e-6, 3)
    max_diff = 0
    for i, expected in enumerate(reference_lrs):
        rates = scheduler.get_last_lr()
        max_diff = max(max_diff, abs(rates[0] - expected), abs(rates[1] - expected * 0.1))
        assert scheduler.last_epoch == i
        if i in (0, 30, 90, 210, 450, 930):
            assert math.isclose(rates[0], 2e-4, rel_tol=1e-14)
        optimizer.step()
        scheduler.step()
        if i == 28:
            saved = copy.deepcopy((optimizer.state_dict(), scheduler.state_dict()))
            scheduler = CosineWarmRestarts(optimizer, 2e-4, 2e-6, 3)
            optimizer.load_state_dict(saved[0])
            scheduler.load_state_dict(saved[1])
    assert max_diff < 1e-18
    print("933 iteration rates per group, including resumed restart boundaries: max difference", max_diff)
    alternative = build_optimizer(torch.nn.Linear(2, 1), "adamw", 2e-4)
    assert isinstance(alternative, torch.optim.AdamW)


def known_poses():
    target = torch.tensor([[0., 0., 10.]]).repeat(3, 1)
    r = torch.eye(3).repeat(3, 1, 1)
    bbox = torch.tensor([[0., 0., 1024., 1024.]]).repeat(3, 1)
    predictions = torch.cat((target.clone(), r[:, :, 0], r[:, :, 1]), dim=1)
    predictions[1, 2] += 2
    predictions[1, 3:] = torch.tensor([0, 1, 0, -1, 0, 0])
    predictions[2, 0] = 0.5  # x=10 m at z=10 m, optical-axis correction 45 degrees
    return predictions, target, r, bbox


def check_metrics():
    p, t, r, b = known_poses()
    model = torch.nn.Linear(9, 9, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(9))
    original = model.weight.detach().clone()
    def metrics():
        return train.validate(model, DataLoader(TensorDataset(p, t, r, b), batch_size=2), CPU)
    values = metrics()
    for key, expected in dict(mean_translation_m=4, median_translation_m=2, mean_rotation_deg=45,
                              median_rotation_deg=45, mean_relative_translation=.4,
                              pose_score=.4 + math.pi/4).items():
        assert math.isclose(values[key], expected, rel_tol=1e-5), (key, values)
    print("Analytic absolute poses across batches of 2 and 1:", values)
    assert torch.equal(original, model.weight) and model.weight.grad is None
    p[0, 2], p[1, 3:], p[2, 0] = -1, 0, math.nan
    invalid = metrics()
    assert invalid["invalid_samples"] == 3 and invalid["pose_score"] is None
    assert min(invalid[key] for key in ("nonfinite", "invalid_rotation", "nonpositive_depth")) >= 1


def check_bad_training():
    for fault in ("zero target", "nonfinite loss", "nonfinite gradient"):
        p, t, r, b = known_poses()
        model = torch.nn.Linear(9, 9)
        if fault == "zero target":
            t[0].zero_()
        elif fault == "nonfinite loss":
            p[0, 0] = math.nan
        else:
            model.weight.register_hook(lambda grad: torch.full_like(grad, math.nan))
        opt = build_optimizer(model, "adamw", 1e-4)
        scheduler = CosineWarmRestarts(opt, 1e-4, 1e-6, 1)
        try:
            train.train_epoch(model, [(p, t, r, b)], PoseLoss(), opt, scheduler,
                              torch.amp.GradScaler("cuda", enabled=False), CPU, None)
        except FloatingPointError as err:
            expected = {"zero target": "Invalid translation target norm", "nonfinite loss": "Nonfinite training loss",
                        "nonfinite gradient": "Nonfinite FP32 gradient"}
            assert expected[fault] in str(err), err
        else:
            raise AssertionError(f"Undetected {fault}")
        assert scheduler.last_epoch == 0


def check_training_reduction():
    p, t, r, b = known_poses()
    model = torch.nn.Linear(9, 9, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(9))
    # Hold the weights fixed so each batch can be compared with the full-batch result.
    opt = torch.optim.SGD(model.parameters(), lr=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1)
    criteria = PoseLoss()
    expected = torch.stack(criteria(p, t, r, b))
    logs = train.train_epoch(model, DataLoader(TensorDataset(p, t, r, b), batch_size=2),
                             criteria, opt, scheduler, torch.amp.GradScaler("cuda", enabled=False), CPU, None)
    actual = [logs[k] for k in ("train_loss", "train_translation_loss", "train_rotation_loss")]
    torch.testing.assert_close(torch.tensor(actual), expected)


def check_overflow(device):
    """Cause real FP16 overflow when the backward seed 65536 is cast to half."""
    for clip in (None, 0.25):
        model = torch.nn.Linear(9, 9).to(device)
        opt = build_optimizer(model, "muon", 1e-4)
        sched = CosineWarmRestarts(opt, 1e-4, 1e-6, 2)
        scaler = torch.amp.GradScaler(device.type, init_scale=65536, growth_interval=2)
        _, t, r, b = known_poses()
        batch = [(torch.ones(1, 9), t[:1], r[:1], b[:1])]

        def loss(out, *args):
            term = out[0, 0]
            return term, term, term * 0

        def run(consecutive_skips=0):
            return train.train_epoch(model, batch, loss, opt, sched, scaler, device, clip, consecutive_skips)

        params = copy.deepcopy(model.state_dict())
        rates = sched.get_last_lr().copy()
        with patch.object(torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clipping:
            log = run()
            assert (log["attempted_batches"], log["successful_updates"], log["skipped_updates"]) == (1, 0, 1)
            assert scaler.get_scale() == 32768 and sched.last_epoch == 0 and sched.get_last_lr() == rates
            assert [g["lr"] for g in opt.param_groups] == rates and not opt.state
            torch.testing.assert_close(params, model.state_dict(), rtol=0, atol=0)
            clipping.assert_not_called()
            for step in (1, 2):
                log = run()
                assert log["successful_updates"] == 1 and log["skipped_updates"] == 0
                assert sched.last_epoch == step and log["consecutive_skips"] == 0
            assert not torch.equal(params["weight"], model.weight)
            assert scaler.get_scale() == 65536 and clipping.call_count == (0 if clip is None else 2)
            # The next backward overflows again. Simulate the end of a checkpointed streak.
            try:
                run(consecutive_skips=train.MAX_CONSECUTIVE_OVERFLOWS - 1)
            except FloatingPointError as err:
                assert "Persistent AMP overflow" in str(err)
            else:
                raise AssertionError("Persistent AMP overflow went unreported")
            assert scaler.get_scale() == 32768 and sched.last_epoch == 2
            batch[0][0].fill_(math.nan)
            try:
                run()
            except FloatingPointError as err:
                assert "Nonfinite training loss" in str(err)
            else:
                raise AssertionError("Nonfinite AMP forward loss went unreported")
            assert scaler.get_scale() == 32768 and sched.last_epoch == 2
    print(device, "FP16 overflow: scale 65536 -> 32768, weights and LR unchanged; two successful steps, scale 65536.")


def tiny_pose_model(*args, **kwargs):
    model = torch.nn.Linear(9, 9)
    with torch.no_grad():
        model.weight.copy_(torch.eye(9))
        model.bias.zero_()
    return model


def check_overflow_resume(c, out, device):
    ds = TensorDataset(*known_poses())
    c = dict(c, batch_size=2, workers=0, epochs=2, cycle_epochs=1)
    control = dict(c, output_dir=str(out / "control"))
    trial = dict(c, output_dir=str(out / "resume"))

    def skip_second_backward(*args, **kwargs):
        model = tiny_pose_model()
        calls = 0

        def overflow(grad):
            nonlocal calls
            calls += 1
            return torch.full_like(grad, math.inf) if calls == 2 else grad

        model.weight.register_hook(overflow)
        return model

    # Exercise fit's real save/load path with a real device GradScaler, including on CPU.
    scaler_type = torch.amp.GradScaler
    with (patch.object(torch.amp, "GradScaler", side_effect=lambda *a, **k: scaler_type(device.type, init_scale=8)),
          patch.object(train, "seed_transforms"), patch.object(train, "save_history")):
        with patch.object(train, "FastPoseViT", skip_second_backward):
            train.fit(control, ds, ds, device)
            train.fit(dict(trial, epochs=1), ds, ds, device)
        def latest(config):
            return torch.load(Path(config["output_dir"]) / "latest.pt", weights_only=False, map_location="cpu")
        interrupted = latest(trial)
        assert interrupted["epoch"] == 1 and interrupted["attempted_batches"] == 2
        assert interrupted["successful_updates"] == interrupted["skipped_updates"] == interrupted["consecutive_skips"] == 1
        assert interrupted["scaler"]["scale"] == 4 and interrupted["scheduler"]["last_epoch"] == 1
        with patch.object(train, "FastPoseViT", tiny_pose_model):
            train.fit(trial, ds, ds, device, resume=True)
        full, resumed = latest(control), latest(trial)
    assert resumed["attempted_batches"] == 4 and resumed["skipped_updates"] == 1 and resumed["consecutive_skips"] == 0
    assert resumed["global_iteration"] == resumed["successful_updates"] == resumed["scheduler"]["last_epoch"] == 3
    assert resumed["history"][-1]["lr_muon_first"] == interrupted["scheduler"]["_last_lr"][0]
    for key in ("scheduler", "scaler", "model", "optimizer"):
        torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
    print(device, "AMP checkpoint: 4 attempted, 3 successful, 1 skipped; exact interrupted/uninterrupted state match.")


def check_continuation(c, out):
    # A small deterministic model allows a bit-for-bit interrupted vs uninterrupted comparison.
    p, t, r, b = known_poses()
    ds = TensorDataset(p, t, r, b)
    c = dict(c, batch_size=2, workers=0, epochs=2, cycle_epochs=1)
    with patch.object(train, "FastPoseViT", tiny_pose_model), patch.object(train, "seed_transforms"):
        control = dict(c, output_dir=str(out / "control"))
        trial = dict(c, output_dir=str(out / "resume"))
        train.fit(control, ds, ds, CPU)
        train.fit(dict(trial, epochs=1), ds, ds, CPU)
        # A checkpoint from before skip tracking has only global_iteration.
        path = Path(trial["output_dir"]) / "latest.pt"
        legacy = torch.load(path, weights_only=False)
        for key in ("successful_updates", "attempted_batches", "skipped_updates", "consecutive_skips"):
            del legacy[key]
        torch.save(legacy, path)
        train.fit(trial, ds, ds, CPU, resume=True)
    def read(name, filename):
        return torch.load(out / name / filename, weights_only=False, map_location="cpu")
    full, resumed = (read(name, "latest.pt") for name in ("control", "resume"))
    assert full["global_iteration"] == resumed["global_iteration"] == 4
    torch.testing.assert_close(full["model"], resumed["model"], rtol=0, atol=0)
    torch.testing.assert_close(full["optimizer"], resumed["optimizer"], rtol=0, atol=0)
    assert full["scheduler"] == resumed["scheduler"]
    assert not torch.equal(full["model"]["weight"], torch.eye(9))
    selected = min(full["history"], key=lambda row: row["pose_score"])
    best = read("resume", "best.pt")
    assert best["epoch"] == selected["epoch"] and best["pose_score"] == selected["pose_score"]
    print("Interrupted vs continuous: model and optimizer max difference 0; best epoch", best["epoch"])
    # A subsequent epoch containing a failed pose still writes latest, but cannot replace best.
    bad_input = p.clone()
    bad_input[0, 2] = -1000
    invalid_val = TensorDataset(bad_input, t, r, b)
    with patch.object(train, "FastPoseViT", tiny_pose_model), patch.object(train, "seed_transforms"):
        train.fit(dict(trial, epochs=3), ds, invalid_val, CPU, resume=True)
    latest = read("resume", "latest.pt")
    assert latest["global_iteration"] == 6 and latest["history"][-1]["pose_score"] is None
    torch.testing.assert_close(best["model"], read("resume", "best.pt")["model"], atol=0, rtol=0)


def check_hst(c, args, out):
    # Use the supplied preserved split sizes, with a tiny subset only for this check.
    import json
    from torchvision.models import ViT_B_16_Weights
    c = dict(c, workers=0, batch_size=2, epochs=1, dataset_root=str(args.dataset_root),
             annotation_dir=str(args.annotation_dir), output_dir=str(out / "hst"))
    for split in ("train", "val"):
        c[f"{split}_count"] = len(json.loads((args.annotation_dir / f"{split}.json").read_text()))
    train_ds, val_ds = train.datasets(c)
    train_ds, val_ds = Subset(train_ds, [0, 1]), Subset(val_ds, [0, 1, 2])
    model = FastPoseViT("vit_b_16", 0, 0, 3, 6, merge_outputs=True, no_mlp=True, pretrained=True)
    swag = ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1.get_state_dict(progress=False, check_hash=True)
    initial = swag["conv_proj.weight"].clone()
    assert torch.equal(initial, model.backbone.conv_proj.weight)
    del swag, model
    train.fit(c, train_ds, val_ds, CPU)
    train.fit(dict(c, epochs=2), train_ds, val_ds, CPU, resume=True)
    latest = torch.load(out / "hst/latest.pt", weights_only=False, map_location="cpu", mmap=True)
    change = (latest["model"]["backbone.conv_proj.weight"] - initial).abs().max().item()
    assert change > 0 and math.isfinite(change) and latest["global_iteration"] == 2
    print("HST resumed at epoch 2; maximum patch weight change", change)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--annotation-dir", type=Path)
    args = parser.parse_args()
    if bool(args.dataset_root) != bool(args.annotation_dir):
        parser.error("Pass both HST paths together.")
    revision = subprocess.check_output(["git", "-C", str(args.reference), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected upstream {REVISION}")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    c = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/fastposevit.yaml").read_text())
    check_optimizer(args.reference)
    check_metrics()
    check_bad_training()
    check_training_reduction()
    with TemporaryDirectory() as tmp:
        check_continuation(c, Path(tmp))
        devices = [CPU]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        else:
            print("CUDA unavailable; CUDA AMP verification pending.")
        for device in devices:
            check_overflow(device)
            check_overflow_resume(c, Path(tmp) / device.type, device)
        if args.dataset_root:
            check_hst(c, args, Path(tmp))


if __name__ == "__main__":
    main()
