#!/usr/bin/env python3
"""Week-1 go/no-go gate: can the overview alone tell which grid cells hold a person?

Model: ImageNet ResNet-18 used fully convolutionally. A 1x1 conv gives a person logit at every
feature-map location; adaptive max pooling reduces that map to the 8x6 grid (one logit per cell).
Trained on the train split, evaluated on val. The test split is never read.

Reported on val:
- cell ROC-AUC over all cells, and within images that contain people;
- the same for the CENTRE PRIOR (each cell scored by how often it held a person in train),
  so a model that only learned "people are in the middle" is not mistaken for a useful one;
- people found when visiting the top-k cells (k = 8, 12, 16 = the planned search budgets),
  for model, prior and random order, on val images with people.

Gate (PLAN.md): model val AUC >= 0.65 -> go. It should also beat the prior.

    python scripts/gate_overview.py --size 512 384
    python scripts/gate_overview.py --size 256 192
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
BUDGETS = (8, 12, 16)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class OverviewFCN(nn.Module):
    def __init__(self, grid: tuple[int, int], pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
        self.body = nn.Sequential(*list(m.children())[:-2])  # stride 32, 512 channels
        self.head = nn.Conv2d(512, 1, kernel_size=1)
        self.pool = nn.AdaptiveMaxPool2d(grid)  # (rows, cols)

    def forward(self, x):  # x: (B, 3, H, W) normalised
        return self.pool(self.head(self.body(x))).squeeze(1)  # (B, rows, cols) logits


def to_tensor(images: np.ndarray, device) -> torch.Tensor:
    x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float().div_(255)
    return (x - MEAN.to(device)) / STD.to(device)


def augment(x: torch.Tensor, y: torch.Tensor, gen: torch.Generator):
    """Random horizontal / vertical flips, applied identically to image and label grid."""
    if torch.rand(1, generator=gen).item() < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1, generator=gen).item() < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    return x, y


@torch.no_grad()
def predict(model, images, device, batch=64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        out.append(torch.sigmoid(model(to_tensor(images[i : i + batch], device))).float().cpu().numpy())
    return np.concatenate(out)


def found_at_k(scores: np.ndarray, counts: np.ndarray, k: int) -> float:
    """Share of people found when visiting each image's k highest-scored cells (images with people only)."""
    keep = counts.sum(axis=(1, 2)) > 0
    s, c = scores[keep].reshape(keep.sum(), -1), counts[keep].reshape(keep.sum(), -1)
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    return float(np.take_along_axis(c, top, axis=1).sum() / c.sum())


def evaluate(scores: np.ndarray, counts: np.ndarray) -> dict:
    y = (counts > 0).astype(int)
    keep = counts.sum(axis=(1, 2)) > 0
    return {
        "auc_all_cells": float(roc_auc_score(y.ravel(), scores.ravel())),
        "auc_images_with_people": float(roc_auc_score(y[keep].ravel(), scores[keep].ravel())),
        **{f"found_at_{k}": found_at_k(scores, counts, k) for k in BUDGETS},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, nargs=2, default=(512, 384), metavar=("W", "H"))
    ap.add_argument("--data", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "gate")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(args.data / f"overviews_{args.size[0]}x{args.size[1]}.npz")
    split = d["split"]
    tr, va = split == "train", split == "val"  # test is never touched here
    Xtr, Ytr, Xva, Yva = d["images"][tr], d["labels"][tr], d["images"][va], d["labels"][va]
    grid = Ytr.shape[1:]
    print(f"device {device} | train {len(Xtr)} | val {len(Xva)} | grid {grid} | input {args.size[0]}x{args.size[1]}")

    pos = (Ytr > 0).mean()
    pos_weight = torch.tensor((1 - pos) / pos, device=device)
    model = OverviewFCN(grid, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    prior = (Ytr > 0).mean(axis=0)  # (rows, cols) train frequency
    prior_scores = np.broadcast_to(prior, Yva.shape).astype(np.float32)
    random_scores = rng.random(Yva.shape).astype(np.float32)

    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for idx in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // args.batch)):
            x = to_tensor(Xtr[idx], device)
            y = torch.from_numpy((Ytr[idx] > 0).astype(np.float32)).to(device)
            x, y = augment(x, y, gen)
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(idx)
        sched.step()
        m = evaluate(predict(model, Xva, device), Yva)
        history.append({"epoch": epoch, "train_loss": total / len(Xtr), **m})
        if best is None or m["auc_all_cells"] > best["auc_all_cells"]:
            best = {"epoch": epoch, **m}
        print(f"epoch {epoch:2d}  loss {total / len(Xtr):.4f}  val AUC {m['auc_all_cells']:.3f} "
              f"(with people {m['auc_images_with_people']:.3f})  found@12 {m['found_at_12']:.2f}  {time.time() - t0:.0f}s")

    final = history[-1]
    result = {
        "input_size": list(args.size), "grid": list(grid), "epochs": args.epochs, "seed": args.seed,
        "pretrained": not args.no_pretrained, "torch": torch.__version__, "device": str(device),
        "train_images": int(len(Xtr)), "val_images": int(len(Xva)), "train_positive_cell_rate": float(pos),
        "model_final_epoch": {k: v for k, v in final.items() if k not in ("epoch", "train_loss")},
        "model_best_epoch": best,  # chosen on val, so optimistic; the gate uses the final epoch
        "centre_prior": evaluate(prior_scores, Yva),
        "random": evaluate(random_scores, Yva),
        "history": history,
    }
    auc, prior_auc = final["auc_all_cells"], result["centre_prior"]["auc_all_cells"]
    result["gate"] = {"threshold": 0.65, "model_auc": auc, "prior_auc": prior_auc,
                      "pass": bool(auc >= 0.65), "beats_prior": bool(auc > prior_auc)}

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"gate_{args.size[0]}x{args.size[1]}_seed{args.seed}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")

    print("\n                     AUC all   AUC w/ people   found@8  found@12  found@16")
    for name, r in (("overview CNN (final)", result["model_final_epoch"]), ("centre prior", result["centre_prior"]), ("random", result["random"])):
        print(f"{name:20s} {r['auc_all_cells']:8.3f} {r['auc_images_with_people']:15.3f} "
              f"{r['found_at_8']:9.2f} {r['found_at_12']:9.2f} {r['found_at_16']:9.2f}")
    verdict = "PASS" if result["gate"]["pass"] else "FAIL"
    print(f"\nGATE {verdict}: model AUC {auc:.3f} vs threshold 0.65; "
          f"{'beats' if result['gate']['beats_prior'] else 'does NOT beat'} centre prior ({prior_auc:.3f})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
