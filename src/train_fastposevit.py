"""Train FastPose-ViT on DLVS3-HST. Run python -m src.train_fastposevit --help."""
import argparse
import json
import math
import os
import platform
import random
import subprocess
import time
from argparse import Namespace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from .fastposevit import FastPoseViT, VIT_MODELS, get_rotation_matrix
from .fastposevit_camera import Camera
from .fastposevit_utils import (bbox_relative_translation_to_translation,
                                get_absolute_orientation, rotation_matrix_to_quaternion)
from .hst_dataset import HSTDataset
from .losses import PoseLoss
from .optimizer import build_optimizer
from .scheduler import CosineWarmRestarts


def datasets(c):
    size = (c["image_size"],) * 2
    if size != VIT_MODELS[c["backbone"]][3]:
        raise ValueError("Crop resolution must match the backbone configuration.")
    args = Namespace(no_pixel_augmentation=not c["pixel_augmentation"],
                     no_spatial_augmentation=not c["spatial_augmentation"],
                     no_bbox_augmentation=not c["bbox_augmentation"],
                     bbox_crop_percent=c["bbox_crop_percent"], do_style_aug=False)
    result = []
    for split in ("train", "val"):
        ds = HSTDataset(c["dataset_root"], split=split, rotation_format="matrix", img_size=size,
                        annotation_dir=c["annotation_dir"], args=args)
        if len(ds) != c[f"{split}_count"]:
            raise ValueError(f"{split} has {len(ds)} records, expected {c[f'{split}_count']}")
        result.append(ds)
    return result


def seed_transforms(dataset, seed):
    if isinstance(dataset, Subset):
        dataset = dataset.dataset
    dataset._selected_transform.set_random_seed(seed)
    if dataset.spatial_transformer is not None:
        dataset.spatial_transformer.spatial_transform.set_random_seed(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    seed_transforms(torch.utils.data.get_worker_info().dataset, seed)


def loader(ds, c, training, epoch, device):
    # Independent epoch seeds make shuffle and augmentation replayable after interruption.
    seed = c["seed"] + epoch * 2 + int(training)
    if c["workers"] == 0:
        seed_transforms(ds, seed)
    return DataLoader(ds, batch_size=c["batch_size"], shuffle=training,
                      num_workers=c["workers"], pin_memory=device.type == "cuda",
                      worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))


# Permit repeated backoff below scale 1, but bound a run with no numerical progress.
MAX_CONSECUTIVE_OVERFLOWS = 32


def train_epoch(model, batches, criterion, optimizer, scheduler, scaler, device, clip, consecutive_skips=0,
                desc="Training"):
    """Advance the cosine schedule once per successful update. Each overflow
    delays the next restart by one attempted batch. Loss means cover all
    examples with a finite forward loss, including skipped updates.
    """
    model.train()
    sums = torch.zeros(3, dtype=torch.float64, device=device)
    seen = 0
    group_names = ["muon" if g.get("use_muon") else
                   ("aux_adam" if "use_muon" in g else "adamw") for g in optimizer.param_groups]
    rates = {f"lr_{name}_{end}": None for name in group_names for end in ("first", "last")}
    attempted = skipped = 0
    amp = scaler.is_enabled()
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(batches, desc=desc, unit="batch", miniters=1, mininterval=1)
    for images, target, rotation, bbox in progress:
        attempted += 1
        images, target, rotation, bbox = (v.to(device, non_blocking=True) for v in (images, target, rotation, bbox))
        norms = torch.linalg.vector_norm(target.float(), dim=1)
        if not (torch.isfinite(norms) & (norms > 0)).all():
            raise FloatingPointError(f"Invalid translation target norm at iteration {scheduler.last_epoch}")
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            output = model(images)
        output = output.float() if isinstance(output, torch.Tensor) else tuple(v.float() for v in output)
        terms = torch.stack(criterion(output, target.float(), rotation.float(), bbox.float()))
        if not torch.isfinite(terms).all():
            raise FloatingPointError(f"Nonfinite training loss at iteration {scheduler.last_epoch}")
        scaler.scale(terms[0]).backward()
        scaler.unscale_(optimizer)
        if not amp or clip is not None:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            finite = torch.stack([torch.linalg.vector_norm(g, ord=math.inf) for g in grads]).isfinite().all()
            if not finite and not amp:
                raise FloatingPointError(f"Nonfinite FP32 gradient at update {scheduler.last_epoch}")
            if finite and clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        sums += terms.detach().double() * images.size(0)
        seen += images.size(0)
        # With one optimizer and default update(), backoff identifies a skipped
        # step. A successful step can leave the scale unchanged or grow it.
        new_scale = scaler.get_scale()
        overflow = amp and new_scale < old_scale
        batch_total, batch_translation, batch_rotation = terms.detach().tolist()
        progress.set_postfix(dict(loss=batch_total, translation=batch_translation, rotation=batch_rotation,
                                  **{f"lr_{name}": g["lr"] for name, g in zip(group_names, optimizer.param_groups)},
                                  skipped=skipped + int(overflow)), refresh=False)
        if overflow:
            skipped += 1
            consecutive_skips += 1
            tqdm.write(f"AMP overflow at batch {attempted}: skipped update after {scheduler.last_epoch} "
                       f"successful updates; scale {old_scale:g} -> {new_scale:g}.")
            if consecutive_skips >= MAX_CONSECUTIVE_OVERFLOWS or new_scale == 0:
                raise FloatingPointError(f"Persistent AMP overflow: {consecutive_skips} consecutive skips, "
                                         f"scale {new_scale:g}")
            continue
        consecutive_skips = 0
        for name, group in zip(group_names, optimizer.param_groups):
            if rates[f"lr_{name}_first"] is None:
                rates[f"lr_{name}_first"] = group["lr"]
            rates[f"lr_{name}_last"] = group["lr"]
        scheduler.step()
    total, translation, rotation = (sums / seen).tolist()
    return dict(train_samples=seen, train_loss=total, train_translation_loss=translation,
                train_rotation_loss=rotation, attempted_batches=attempted,
                successful_updates=attempted - skipped, skipped_updates=skipped,
                consecutive_skips=consecutive_skips, **rates)


def valid_rotations(r):
    eye = torch.eye(3, device=r.device)
    return (torch.isfinite(r).all(dim=(1, 2)) &
            ((r.mT @ r - eye).abs().amax(dim=(1, 2)) < 1e-4) &
            ((torch.linalg.det(r) - 1).abs() < 1e-4))


def pose_errors(output, target, target_r, bbox):
    """Return per-image absolute-pose errors and failure counts; geometry uses float32."""
    u, raw = output.split((3, 6), dim=1) if isinstance(output, torch.Tensor) else output
    u, raw, target, target_r, bbox = (x.float() for x in (u, raw, target, target_r, bbox))
    t = bbox_relative_translation_to_translation(u, bbox, Camera)
    gt = bbox_relative_translation_to_translation(target, bbox, Camera)
    if not (valid_rotations(target_r) & torch.isfinite(gt).all(1) & (gt[:, 2] > 0)).all():
        raise ValueError("Invalid absolute ground-truth pose in validation")
    r = get_rotation_matrix(raw)
    finite = torch.isfinite(torch.cat((u, raw, t), dim=1)).all(1)
    proper = valid_rotations(r)
    positive = t[:, 2] > 0
    valid = finite & proper & positive
    counts = dict(nonfinite=int((~finite).sum()), invalid_rotation=int((~proper).sum()),
                  nonpositive_depth=int((t[:, 2] <= 0).sum()), invalid_samples=int((~valid).sum()))
    # Invalid samples disqualify the entire epoch from scoring and checkpoint selection.
    if not valid.all():
        return None, counts
    q = get_absolute_orientation(t, rotation_matrix_to_quaternion(r))
    truth = get_absolute_orientation(gt, rotation_matrix_to_quaternion(target_r))
    truth = torch.where((q * truth).sum(1, keepdim=True) < 0, -truth, truth)
    norm = torch.linalg.vector_norm
    angle = 4 * torch.atan2(norm(q - truth, dim=1), norm(q + truth, dim=1))
    distance = norm(t - gt, dim=1)
    relative = distance / norm(gt, dim=1)
    errors = torch.stack((distance, angle, relative), dim=1)
    if not torch.isfinite(errors).all():
        raise FloatingPointError("Nonfinite reconstructed validation error")
    return errors.cpu(), counts


@torch.inference_mode()
def validate(model, batches, device, desc="Validation"):
    model.eval()
    errors = []
    counts = dict(val_samples=0, nonfinite=0, invalid_rotation=0, nonpositive_depth=0, invalid_samples=0)
    for batch in tqdm(batches, desc=desc, unit="batch", miniters=1, mininterval=1):
        image, target, rotation, bbox = (v.to(device, non_blocking=True) for v in batch)
        values, failures = pose_errors(model(image), target, rotation, bbox)
        for key, n in failures.items():
            counts[key] += n
        counts["val_samples"] += len(image)
        if values is not None:
            errors.append(values)
    keys = ("mean_translation_m", "median_translation_m", "mean_rotation_deg", "median_rotation_deg",
            "mean_relative_translation", "pose_score")
    if counts["invalid_samples"]:
        return dict(**counts, **dict.fromkeys(keys))
    distance, angle, relative = torch.cat(errors).double().unbind(1)
    degrees = angle.rad2deg()
    values = (distance.mean(), distance.quantile(0.5), degrees.mean(), degrees.quantile(0.5),
              relative.mean(), (relative + angle).mean())
    return dict(**counts, **dict(zip(keys, map(float, values))))


def atomic_save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    print(f"Saving checkpoint {path} ...", flush=True)
    torch.save(obj, tmp)
    os.replace(tmp, path)
    print(f"Saved checkpoint {path}", flush=True)


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save_history(out, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    write_json(out / "history.json", history)
    plots = {"train_loss": ("Total training loss", ["train_loss"]),
             "train_translation_loss": ("Training translation loss", ["train_translation_loss"]),
             "train_rotation_loss": ("Training rotation loss", ["train_rotation_loss"]),
             "translation": ("Validation translation error (m)", ["mean_translation_m", "median_translation_m"]),
             "rotation": ("Validation rotation error (degrees)", ["mean_rotation_deg", "median_rotation_deg"]),
             "relative_translation": ("Mean relative translation error", ["mean_relative_translation"]),
             "pose_score": ("Validation pose score", ["pose_score"]),
             "learning_rates": ("Learning rate", [k for k in history[-1] if k.startswith("lr_")])}
    for name, (label, fields) in plots.items():
        fig, ax = plt.subplots()
        for field in fields:
            ax.plot([row["epoch"] for row in history], [row[field] for row in history], label=field)
        ax.set(xlabel="Epoch", ylabel=label)
        if len(fields) > 1:
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{name}.png")
        plt.close(fig)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def fit(c, train, val, device, resume=False):
    """Run or resume an epoch-boundary checkpoint in a dedicated output directory."""
    if min(len(train), len(val), c["batch_size"], c["epochs"]) < 1:
        raise ValueError("Both splits, batch size and epoch count must be positive")
    if c["clip_grad_norm"] is not None and c["clip_grad_norm"] <= 0:
        raise ValueError("clip_grad_norm must be positive or null")
    out = Path(c["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    if not resume and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory or resume {latest}")
    state = None
    if resume:
        if latest.is_file():
            state = torch.load(latest, map_location="cpu", weights_only=False)
        else:
            # A Colab session may end before its first validation/checkpoint finishes.
            files = {path.name for path in out.iterdir()}
            if "run.json" not in files or files - {"run.json", "latest.pt.tmp"}:
                raise FileNotFoundError(f"No resumable checkpoint at {latest}")
            if json.loads((out / "run.json").read_text())["config"] != c:
                raise ValueError("Interrupted first epoch used a different configuration")
            print("Restarting the interrupted first epoch from its configured initialization.")
    if state:
        changed = [k for k in c if k != "epochs" and c[k] != state["config"].get(k)]
        if changed or c["epochs"] < state["epoch"]:
            raise ValueError(f"Incompatible resume configuration: {changed} or epoch limit")
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    model = FastPoseViT(c["backbone"], 0, 0, 3, 6, merge_outputs=c["merge_outputs"], no_mlp=True,
                        nb_class_tokens=c["nb_class_tokens"], pretrained=c["pretrained"] and state is None).to(device)
    criterion = PoseLoss(c["translation_loss"], c["rotation_loss"])
    scale = c["batch_size"] / 4
    optimizer = build_optimizer(model, c["optimizer"], c["max_lr"] * scale)
    steps = math.ceil(len(train) / c["batch_size"])
    scheduler = CosineWarmRestarts(optimizer, c["max_lr"] * scale, c["min_lr"] * scale, steps,
                                   c["cycle_epochs"], c["cycle_multiplier"])
    scaler = torch.amp.GradScaler("cuda", enabled=c["amp"] and device.type == "cuda")
    history = []
    best = None
    best_epoch = None
    attempted_batches = skipped_updates = consecutive_skips = 0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        best, history = state["best_score"], state["history"]
        best_epoch = state["best_epoch"]
        # Older checkpoints predate overflow handling: every completed batch took a step.
        successful = state.get("successful_updates", state["global_iteration"])
        attempted_batches = state.get("attempted_batches", successful)
        skipped_updates = state.get("skipped_updates", 0)
        consecutive_skips = state.get("consecutive_skips", 0)
        if not (scheduler.last_epoch == state["global_iteration"] == successful and
                attempted_batches == successful + skipped_updates == state["epoch"] * steps and
                0 <= consecutive_skips <= skipped_updates and len(history) == state["epoch"]):
            raise ValueError("Checkpoint iteration or epoch disagrees with data loader")
        # If interrupted between the latest and best writes, finish publishing the best.
        if best_epoch == state["epoch"]:
            atomic_save(out / "best.pt", dict(epoch=best_epoch, pose_score=best, model=state["model"], config=c))
        restore_rng(state["rng"])
        del state
    wrapped = torch.compile(model) if c["compile"] else model
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                              text=True, capture_output=True, check=True).stdout.strip()
    meta = dict(config=c, revision=revision, python=platform.python_version(), platform=platform.platform(),
                torch=torch.__version__, torchvision=version("torchvision"), albumentationsx=version("albumentationsx"),
                cuda=torch.version.cuda, device=str(device),
                hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                total_parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    write_json(out / "run.json", meta)
    if history:
        save_history(out, history)
    for epoch in range(len(history) + 1, c["epochs"] + 1):
        start = time.monotonic()
        epoch_label = f"Epoch {epoch}/{c['epochs']}"
        trained = train_epoch(wrapped, loader(train, c, True, epoch, device), criterion, optimizer,
                              scheduler, scaler, device, c["clip_grad_norm"], consecutive_skips,
                              desc=f"{epoch_label} Training")
        attempted_batches += trained["attempted_batches"]
        skipped_updates += trained["skipped_updates"]
        consecutive_skips = trained["consecutive_skips"]
        metrics = validate(wrapped, loader(val, c, False, epoch, device), device, desc=f"{epoch_label} Validation")
        row = dict(epoch=epoch, global_iteration=scheduler.last_epoch, git_revision=revision, **trained, **metrics,
                   seconds=time.monotonic() - start)
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        score = metrics["pose_score"]
        if score is not None and (best is None or score < best):
            best, best_epoch = score, epoch
        atomic_save(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                                 epoch=epoch, global_iteration=scheduler.last_epoch, best_score=best,
                                 attempted_batches=attempted_batches, successful_updates=scheduler.last_epoch,
                                 skipped_updates=skipped_updates, consecutive_skips=consecutive_skips,
                                 best_epoch=best_epoch,
                                 config=c, history=history, rng=rng_state()))
        if epoch == best_epoch:
            atomic_save(out / "best.pt", dict(epoch=epoch, pose_score=best, model=model.state_dict(), config=c))
        save_history(out, history)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fastposevit.yaml"))
    for name in ("dataset-root", "annotation-dir", "output-dir"):
        parser.add_argument("--" + name)
    parser.add_argument("--resume", action="store_true", help="Restore trusted latest.pt in the output directory")
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for key in ("dataset_root", "annotation_dir", "output_dir"):
        if getattr(args, key):
            c[key] = getattr(args, key)
    fit(c, *datasets(c), torch.device("cuda" if torch.cuda.is_available() else "cpu"), args.resume)


if __name__ == "__main__":
    main()
