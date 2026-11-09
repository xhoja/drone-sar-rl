"""Overview model: from the whole photo seen at altitude to a person probability per grid cell.

Architecture: ImageNet ResNet-18 used fully convolutionally (stride 32), spatial dropout, a 1x1
convolution giving a person logit at every feature location, and adaptive max pooling to the
6x8 search grid. Max pooling expresses "a cell holds a person if any location in it does"
(multiple-instance pooling).

Training follows the nested cross-validation protocol: for outer fold k the model is fitted on
three folds, early-stopped on the inner fold (k+1) mod 5, and evaluated on fold k, which never
influences training or stopping.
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

from sar import metrics as M

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@dataclass
class OverviewConfig:
    input_size: tuple[int, int] = (512, 384)  # model input (W, H); overviews are upsampled to it
    pretrained: bool = True
    dropout: float = 0.2
    label_smoothing: float = 0.05
    augment: bool = True
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-2
    batch: int = 32
    max_epochs: int = 25
    patience: int = 4  # early stopping on inner-fold within-image AUC; 0 = train max_epochs, keep last
    seed: int = 0
    arch: str = "resnet18"  # resnet18 | resnet34 | convnext_tiny (all ImageNet-pretrained, stride 32)
    tta_oof: bool = False  # average the out-of-fold logits over the 4 flips


ARCHS = ("resnet18", "resnet34", "convnext_tiny")


def _backbone(arch: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Stride-32 feature extractor and its channel count."""
    tv = torchvision.models
    if arch in ("resnet18", "resnet34"):
        w = {"resnet18": tv.ResNet18_Weights, "resnet34": tv.ResNet34_Weights}[arch].IMAGENET1K_V1 if pretrained else None
        m = getattr(tv, arch)(weights=w)
        return nn.Sequential(*list(m.children())[:-2]), 512
    if arch == "convnext_tiny":
        m = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        return m.features, 768
    raise ValueError(f"unknown arch {arch}; choose from {ARCHS}")


class OverviewFCN(nn.Module):
    def __init__(self, grid=(6, 8), pretrained=True, dropout=0.2, arch="resnet18"):
        super().__init__()
        self.body, ch = _backbone(arch, pretrained)
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(ch, 1, kernel_size=1)
        self.pool = nn.AdaptiveMaxPool2d(grid)

    def forward(self, x):
        return self.pool(self.head(self.drop(self.body(x)))).squeeze(1)  # (B, rows, cols) logits


def to_input(images: np.ndarray, device, input_size) -> torch.Tensor:
    """uint8 (B, H, W, 3) -> float (B, 3, h, w) in [0, 1], bilinearly resized to input_size (W, H)."""
    x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float().div_(255)
    if (x.shape[-1], x.shape[-2]) != tuple(input_size):
        x = F.interpolate(x, size=(input_size[1], input_size[0]), mode="bilinear", align_corners=False)
    return x


def normalise(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x: torch.Tensor, y: torch.Tensor, gen: torch.Generator):
    """Label-consistent augmentation on a GPU batch of [0,1] images and (B, rows, cols) targets.

    - per-sample horizontal / vertical flips (the 4:3 frame allows the flip subgroup of D4);
    - per-sample brightness (x0.8-1.2) and contrast (x0.8-1.2) jitter: lighting and season;
    - per-batch altitude jitter: downscale by s in [0.6, 1] and upsample back (flying higher).
    """
    b = x.shape[0]
    dev = x.device
    r = torch.rand(b, 4, generator=gen).to(dev)
    hf, vf = r[:, 0] < 0.5, r[:, 1] < 0.5
    x = torch.where(hf.view(-1, 1, 1, 1), x.flip(-1), x)
    y = torch.where(hf.view(-1, 1, 1), y.flip(-1), y)
    x = torch.where(vf.view(-1, 1, 1, 1), x.flip(-2), x)
    y = torch.where(vf.view(-1, 1, 1), y.flip(-2), y)
    bright = (0.8 + 0.4 * r[:, 2]).view(-1, 1, 1, 1)
    contrast = (0.8 + 0.4 * r[:, 3]).view(-1, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean) * bright
    s = 0.6 + 0.4 * torch.rand(1, generator=gen).item()
    if s < 0.98:
        h, w = x.shape[-2:]
        x = F.interpolate(F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False, antialias=True),
                          size=(h, w), mode="bilinear", align_corners=False)
    return x.clamp_(0, 1), y


@torch.no_grad()
def predict_logits(model, images: np.ndarray, device, input_size, batch=64, tta=False) -> np.ndarray:
    """Cell logits (N, rows, cols). tta: average logits over identity, h-flip, v-flip and both."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = normalise(to_input(images[i : i + batch], device, input_size))
        if not tta:
            out.append(model(x).float().cpu().numpy())
            continue
        acc = model(x).float()
        acc += model(x.flip(-1)).float().flip(-1)
        acc += model(x.flip(-2)).float().flip(-2)
        acc += model(x.flip(-1).flip(-2)).float().flip(-1).flip(-2)
        out.append((acc / 4).cpu().numpy())
    return np.concatenate(out)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_platt(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Platt scaling (Platt, 1999): p = sigmoid(a * logit + b), fitted by logistic regression.

    Needed instead of temperature scaling alone because the positive-class weight in the loss
    shifts all logits upwards; a temperature can rescale but not shift them.
    """
    from sklearn.linear_model import LogisticRegression

    z, y = logits.reshape(-1, 1).astype(np.float64), (labels > 0).ravel().astype(int)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature T minimising binary NLL of sigmoid(logit / T) (Guo et al., 2017), by 1-D search."""
    z, y = logits.ravel().astype(np.float64), (labels > 0).ravel().astype(np.float64)

    def nll(t):
        p = np.clip(sigmoid(z / t), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 200))
    t0 = grid[int(np.argmin([nll(t) for t in grid]))]
    fine = np.linspace(t0 * 0.8, t0 * 1.25, 100)
    return float(fine[int(np.argmin([nll(t) for t in fine]))])


def train_fold(images_tr, y_tr, images_va, y_va, cfg: OverviewConfig, device, grid=(6, 8), log=print):
    """Train one model; early-stop on (images_va, y_va) by within-image AUC. Returns (model, history)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = OverviewFCN(grid, cfg.pretrained, cfg.dropout, cfg.arch).to(device)
    backbone = list(model.body.parameters())
    head = list(model.head.parameters())
    opt = torch.optim.AdamW([{"params": backbone, "lr": cfg.lr_backbone if cfg.pretrained else cfg.lr_head},
                             {"params": head, "lr": cfg.lr_head}], weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)
    pos = float((y_tr > 0).mean())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=device))
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    eps = cfg.label_smoothing

    best, best_state, wait, history = -math.inf, None, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for idx in np.array_split(rng.permutation(len(images_tr)), max(1, len(images_tr) // cfg.batch)):
            x = to_input(images_tr[idx], device, cfg.input_size)
            y = torch.from_numpy((y_tr[idx] > 0).astype(np.float32)).to(device)
            if cfg.augment:
                x, y = augment(x, y, gen)
            y = y * (1 - eps) + eps / 2
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(normalise(x)).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(idx)
        sched.step()
        z_va = predict_logits(model, images_va, device, cfg.input_size)
        score = M.within_image_auc(z_va, y_va)
        history.append({"epoch": epoch, "train_loss": total / len(images_tr), "inner_within_auc": score,
                        "inner_recall_at_8": M.recall_at_k(z_va, y_va, 8), "seconds": time.time() - t0})
        log(f"    epoch {epoch:2d}  loss {total / len(images_tr):.4f}  inner within-AUC {score:.3f}  "
            f"recall@8 {history[-1]['inner_recall_at_8']:.2f}  {time.time() - t0:.0f}s")
        if cfg.patience <= 0:
            continue
        if score > best + 1e-4:
            best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                log(f"    early stop at epoch {epoch}; best epoch {epoch - wait}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def nested_cv(images, labels, fold, cfg: OverviewConfig, device, k=5, train_frac=1.0, log=print, ckpt_dir=None):
    """Nested 5-fold CV. Returns dict with OOF logits for every training image and per-fold histories.

    train_frac < 1 subsamples the training folds' images (learning curve), seeded by cfg.seed.
    """
    oof = np.full(labels.shape, np.nan, dtype=np.float32)
    folds_out = []
    rng = np.random.default_rng(cfg.seed + 1000)
    for outer in range(k):
        inner = (outer + 1) % k
        tr = np.where((fold >= 0) & (fold != outer) & (fold != inner))[0]
        if train_frac < 1:
            tr = np.sort(rng.choice(tr, size=max(1, int(round(train_frac * len(tr)))), replace=False))
        va, te = np.where(fold == inner)[0], np.where(fold == outer)[0]
        log(f"  outer fold {outer}: train {len(tr)} | early-stop on fold {inner} ({len(va)}) | evaluate fold {outer} ({len(te)})")
        ck = ckpt_dir / f"fold{outer}.pt" if ckpt_dir is not None else None
        if ck is not None and ck.exists() and torch.load(ck, map_location="cpu").get("history"):
            saved = torch.load(ck, map_location="cpu")  # resume: this fold finished in an earlier session
            model = OverviewFCN(labels.shape[1:], False, cfg.dropout, cfg.arch).to(device)
            model.load_state_dict(saved["state_dict"])
            hist = saved["history"]
            log(f"    restored {ck.name} ({len(hist)} epochs)")
        else:
            model, hist = train_fold(images[tr], labels[tr], images[va], labels[va], cfg, device, labels.shape[1:], log)
        oof[te] = predict_logits(model, images[te], device, cfg.input_size, tta=cfg.tta_oof)
        m = M.search_metrics(oof[te], labels[te])
        best_epoch = max(hist, key=lambda h: h["inner_within_auc"])["epoch"] if cfg.patience > 0 else len(hist)
        folds_out.append({"outer": outer, "inner": inner, "n_train": len(tr), "epochs_run": len(hist),
                          "best_epoch": best_epoch, "final_train_loss": hist[-1]["train_loss"], **m, "history": hist})
        log(f"  -> fold {outer}: within-AUC {m['within_image_auc']:.3f}  recall@8 {m['recall_at_8']:.3f}  pooled AUC {m['pooled_auc']:.3f}")
        if ckpt_dir is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "history": hist}, ckpt_dir / f"fold{outer}.pt")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {"oof_logits": oof, "folds": folds_out}


def gradcam(model, image: np.ndarray, cell: tuple[int, int], device, input_size) -> np.ndarray:
    """Grad-CAM (Selvaraju et al., 2017) for one cell's logit, at the last convolutional block.

    Returns a heat map (h, w) in [0, 1] at the model-input resolution.
    """
    model.eval()
    feats = {}

    def hook(_, __, out):
        out.retain_grad()
        feats["a"] = out

    h = model.body[-1].register_forward_hook(hook)
    try:
        x = normalise(to_input(image[None], device, input_size)).requires_grad_(True)
        logits = model(x)
        model.zero_grad(set_to_none=True)
        logits[0, cell[0], cell[1]].backward()
        a, g = feats["a"], feats["a"].grad
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.max() + 1e-9)
        return cam.detach().cpu().numpy()
    finally:
        h.remove()


def recalibrate_oof(logits: np.ndarray, labels: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Cross-fitted Platt scaling: photos of fold f are calibrated with (a, b) fitted on the other folds."""
    out = np.empty_like(logits, dtype=np.float32)
    for f in np.unique(fold):
        a, b = fit_platt(logits[fold != f], labels[fold != f])
        out[fold == f] = a * logits[fold == f] + b
    return out


def search_with_prior(data, prior_logit_cal: np.ndarray, ids, levels=(16, 24, 32),
                      policies=("greedy_overview", "greedy_distance", "greedy_posterior"), log=lambda *a: None):
    """Share of people found by the greedy baselines when the episodes' overview prior is replaced.

    data: EpisodeData (notebook 05); prior_logit_cal: (N, rows, cols) calibrated logits aligned to ``ids``.
    Everything else (detector, people, belief model fitted on the other folds) stays as in notebook 05.
    Returns the episode DataFrame of evaluate_baselines for photos with people.
    """
    from sar.baselines import baseline_policies, evaluate_baselines

    pos = {str(i): k for k, i in enumerate(np.asarray(ids).astype(str))}
    d = data.subset(np.arange(len(data)))
    d.prior_logit = np.asarray(prior_logit_cal, np.float32)[[pos[str(i)] for i in d.ids]]
    pols = lambda tl, s: [p for p in baseline_policies(tl, s) if p.name in policies]
    return evaluate_baselines(d, levels, detectors=("cnn",), include_empty=False, policies=pols, log=log)
