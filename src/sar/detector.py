"""Cell detector: does this 500x500 px cell (seen up close) contain a person?

Two architectures: ImageNet ResNet-18 fine-tuned (transfer learning) and a small CNN trained from
scratch. Training uses class-balanced sampling (all positives + neg_ratio x as many negatives per
epoch), optional focal loss and optional hard-negative mining, D4 + photometric augmentation, and
early stopping on the inner fold of the nested cross-validation (see sar.overview for the protocol).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import average_precision_score
from torchvision.transforms import v2 as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


@dataclass
class DetectorConfig:
    arch: str = "resnet18"  # resnet18 | scratch
    rule: str = "centre"  # training target: centre | overlap25 | soft
    loss: str = "bce"  # bce (with balanced sampling) | focal
    focal_gamma: float = 2.0
    hard_negatives: bool = False
    neg_ratio: int = 4
    dropout: float = 0.3
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-2
    batch: int = 128
    max_epochs: int = 12
    patience: int = 3
    input_size: int = 224
    workers: int = 2
    seed: int = 0


class ScratchCNN(nn.Module):
    """Four conv blocks (32-64-128-256 channels, BN, ReLU, max-pool), global average pool, dropout, linear."""

    def __init__(self, dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for c in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class ResNetCell(nn.Module):
    def __init__(self, dropout=0.3, pretrained=True):
        super().__init__()
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Identity()
        self.backbone = m
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 1))

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)


def make_model(cfg: DetectorConfig, pretrained=True) -> nn.Module:
    return ResNetCell(cfg.dropout, pretrained) if cfg.arch == "resnet18" else ScratchCNN(cfg.dropout)


def train_transform(size=224):
    """D4 symmetries (flips + 90-degree rotation), lighting, blur, small scale changes."""
    return T.Compose([
        T.ToImage(), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomApply([T.RandomRotation((90, 90))], p=0.5),
        T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.ColorJitter(0.3, 0.3, 0.25, 0.03), T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
        T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD),
    ])


def eval_transform(size=224):
    return T.Compose([T.ToImage(), T.Resize(size, antialias=True), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


class PatchDataset(torch.utils.data.Dataset):
    def __init__(self, paths, targets, transform):
        self.paths, self.targets, self.transform = list(paths), np.asarray(targets, np.float32), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.targets[i]


def focal_loss(logits, target, gamma=2.0):
    """Binary focal loss (Lin et al., 2017): (1 - p_t)^gamma * BCE; supports soft targets."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    return ((1 - p_t) ** gamma * bce).mean()


@torch.no_grad()
def predict_logits(model, paths, device, size=224, batch=256, workers=2, tta=False) -> np.ndarray:
    ds = PatchDataset(paths, np.zeros(len(paths)), eval_transform(size))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=device.type == "cuda")
    model.eval()
    out = []
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            z = model(x).float()
            if tta:
                z = (z + model(x.flip(-1)).float() + model(x.flip(-2)).float() + model(x.transpose(-1, -2)).float()) / 4
        out.append(z.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def train_fold(paths_tr, y_tr, paths_va, yeval_va, cfg: DetectorConfig, device, log=print, init_state=None):
    """Train on (paths_tr, y_tr) with balanced sampling; early-stop on average precision of yeval_va > 0.

    y_tr is the training target under cfg.rule (soft targets allowed); yeval_va is the common
    evaluation target (binary). init_state (a state dict) starts from trained weights instead of
    ImageNet, for fine-tuning on a new dataset. Returns (model, history).
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = make_model(cfg, pretrained=init_state is None)
    if init_state is not None:
        model.load_state_dict(init_state)
    model = model.to(device)
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in model.parameters() if id(p) not in head_ids]
    lr_body = cfg.lr_backbone if cfg.arch == "resnet18" else cfg.lr_head
    opt = torch.optim.AdamW([{"params": body_params, "lr": lr_body}, {"params": head_params, "lr": cfg.lr_head}],
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pos = np.where(y_tr > 0)[0]
    neg = np.where(y_tr <= 0)[0]
    n_neg = min(len(neg), cfg.neg_ratio * len(pos))
    tf = train_transform(cfg.input_size)
    paths_tr = np.asarray(paths_tr)

    best, best_state, wait, history = -math.inf, None, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        if cfg.hard_negatives and epoch > 1:
            # Score a random candidate pool of negatives; keep the hardest half, fill the rest at random.
            cand = rng.choice(neg, size=min(len(neg), 3 * n_neg), replace=False)
            z = predict_logits(model, paths_tr[cand], device, cfg.input_size, workers=cfg.workers)
            hard = cand[np.argsort(-z)[: n_neg // 2]]
            rest = rng.choice(np.setdiff1d(neg, hard), size=n_neg - len(hard), replace=False)
            chosen_neg = np.concatenate([hard, rest])
        else:
            chosen_neg = rng.choice(neg, size=n_neg, replace=False)
        idx = rng.permutation(np.concatenate([pos, chosen_neg]))
        dl = torch.utils.data.DataLoader(PatchDataset(paths_tr[idx], y_tr[idx], tf), batch_size=cfg.batch, shuffle=False,
                                         num_workers=cfg.workers, pin_memory=amp, drop_last=False)
        model.train()
        total, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                z = model(x).float()
            loss = focal_loss(z, y, cfg.focal_gamma) if cfg.loss == "focal" else F.binary_cross_entropy_with_logits(z, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
            n += len(y)
        sched.step()
        zv = predict_logits(model, paths_va, device, cfg.input_size, workers=cfg.workers)
        ap = float(average_precision_score(yeval_va > 0, zv))
        history.append({"epoch": epoch, "train_loss": total / n, "inner_ap": ap, "seconds": time.time() - t0})
        log(f"    epoch {epoch:2d}  loss {total / n:.4f}  inner AP {ap:.3f}  {time.time() - t0:.0f}s")
        if ap > best + 1e-4:
            best, best_state, wait = ap, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                log(f"    early stop at epoch {epoch}; best epoch {epoch - wait}")
                break
    model.load_state_dict(best_state)
    return model, history


def threshold_at_fpr(scores_neg: np.ndarray, fpr: float = 0.05) -> float:
    """Smallest threshold whose false-positive rate on the given negatives is <= fpr."""
    return float(np.quantile(scores_neg, 1 - fpr))


def config_dict(cfg: DetectorConfig) -> dict:
    return asdict(cfg)
