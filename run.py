"""Generate or evaluate adversarial NTU60 skeleton sequences."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import random
import sys

import numpy as np
from omegaconf import OmegaConf
import torch

from nova import NOVA


def load_model(model_root, factory_spec, weights, device):
    module_name, separator, factory_name = factory_spec.partition(":")
    if not separator or not module_name or not factory_name.isidentifier():
        raise ValueError("Expected a model factory in module:function format")
    if not model_root.is_dir():
        raise ValueError("Model root must be an existing directory")
    sys.path.insert(0, str(model_root.resolve()))
    factory = getattr(import_module(module_name), factory_name)
    model = factory(weights)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("The model factory must return a torch.nn.Module")
    return model.to(device).eval().requires_grad_(False)


def attack_batch(model, clean, labels, cfg):
    options = OmegaConf.to_container(cfg.nova)
    bone = options.pop("bone_weight")
    smooth = options.pop("smooth_weight")
    batch = NOVA(**options).bind(clean, cfg.epsilon, bone_weight=bone, smooth_weight=smooth)
    state = clean.clone().detach()
    mask = batch.valid_mask.expand_as(clean).to(clean.dtype)
    axes = tuple(range(1, clean.ndim))
    count = mask.sum(dim=axes, keepdim=True).clamp_min(1.0)
    for step in range(cfg.steps):
        state = state.detach().requires_grad_(True)
        logits = model(state)
        gradient, _ = batch.gradient(model, state, labels, step, logits=logits)
        if torch.all(logits.argmax(1) != labels):
            break
        with torch.no_grad():
            scale = (gradient.abs() * mask).sum(dim=axes, keepdim=True) / count
            direction = gradient * mask / scale.clamp_min(1e-12)
            updated = state.detach() + (-cfg.step_size * direction)
            delta = (updated - clean).clamp(-cfg.epsilon, cfg.epsilon)
            state = (clean + delta * batch.valid_mask).detach()
    return state.detach()


@torch.inference_mode()
def predict(model, data, batch_size, device):
    return np.concatenate([
        model(torch.from_numpy(batch).to(device)).argmax(1).cpu().numpy()
        for batch in (data[start:start + batch_size] for start in range(0, len(data), batch_size))
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--model-factory", required=True, help="Model factory as module:function")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--out", type=Path)
    outputs.add_argument("--evaluate", type=Path, help="Saved generation directory")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("This runner requires CUDA")
    torch.cuda.set_device(device)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    model = load_model(args.model_root, args.model_factory, args.weights, device)
    data = np.load(args.data, allow_pickle=False)
    labels = np.load(args.labels, allow_pickle=False)
    if (data.dtype != np.float32 or data.shape != (len(labels), 3, 60, 25, 2)
            or labels.ndim != 1 or not len(labels) or labels.dtype.kind not in "iu"
            or labels.min() < 0 or labels.max() >= 60 or not np.isfinite(data).all()):
        parser.error("Expected finite float32 [N,3,60,25,2] and integer [N] labels in [0,59]")
    labels = labels.astype(np.int64, copy=False)
    if args.evaluate is not None:
        folder = args.evaluate
        ids = np.load(folder / "source_indices.npy", allow_pickle=False)
        saved_labels = np.load(folder / "adv_label.npy", allow_pickle=False)
        adv = np.load(folder / "adv_data.npy", allow_pickle=False)
        if (not np.array_equal(labels[ids], saved_labels) or adv.shape != data[ids].shape
                or not np.array_equal(data[ids], np.load(folder / "clean_data.npy", allow_pickle=False))):
            raise ValueError("Saved example identities differ from the supplied clean data")
        eligible = predict(model, data[ids], cfg.batch_size, device) == saved_labels
        success = predict(model, adv, cfg.batch_size, device) != saved_labels
        n = int(eligible.sum())
        print(json.dumps(dict(clean_correct=n, evaluated=len(ids),
                              whitebox_asr=float(success[eligible].mean()) if n else None)))
        return

    ids = np.flatnonzero(predict(model, data, 16, device) == labels)
    if not len(ids):
        raise ValueError("No clean inputs classified correctly by the model")
    args.out.mkdir(parents=True, exist_ok=False)
    clean, truth = data[ids], labels[ids]
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(clean), torch.from_numpy(truth)),
        batch_size=cfg.batch_size, shuffle=False, drop_last=False)
    batches = []
    for x, y in loader:
        batches.append(attack_batch(model, x.to(device), y.to(device), cfg).cpu().numpy())
    adv = np.concatenate(batches)
    mask = np.any(clean != 0, axis=(1, 3), keepdims=True)
    delta = adv - clean
    if not np.isfinite(adv).all() or np.abs(delta).max() > cfg.epsilon + 1e-6 or np.any(delta * ~mask):
        raise ValueError("Output failed finite-value, perturbation-budget or padding checks")
    for name, value in dict(clean_data=clean, clean_label=truth, adv_data=adv,
                            adv_label=truth, source_indices=ids).items():
        np.save(args.out / (name + ".npy"), value)
    OmegaConf.save(cfg, args.out / "config.yaml")
    print(f"Saved {len(ids)} examples with correct clean predictions to {args.out}")


if __name__ == "__main__":
    main()
