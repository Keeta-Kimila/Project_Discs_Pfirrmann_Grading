"""B0 training: 2D U-Net on sagittal slices, fixed iteration budget, checkpoint + resume (Colab can disconnect)."""
import csv, json, math, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import config as C
from .data import load_cached
from .metrics import dice_per_class
from .model import UNet2D

B0 = dict(run_name="B0", seed=0, epochs=100, iters_per_epoch=250, batch_size=12, patch=384, lr=1e-2,
          weight_decay=3e-5, momentum=0.99, grad_clip=12.0, fg_prob=0.33, base_ch=32, levels=6,
          val_every=5, val_select=20, num_workers=2, amp=True)


def pack_series(series, cache_dir=None):
    """Pack the cached training volumes into two flat files on local disk (image float16, label uint8), once.

    Training then reads slices through np.memmap: the main process and every DataLoader worker share the OS page
    cache instead of each holding (or copy-on-write duplicating) ~4-5 GB of arrays, which crashed Colab's 12.7 GB RAM.
    Returns (pack_dir, index) with index rows (offset, L, S, P) and per-series foreground slice lists.
    """
    import hashlib
    cache_dir = Path(cache_dir or C.CACHE_DIR)
    key = hashlib.md5(",".join(series).encode()).hexdigest()[:10]
    pack = cache_dir / f"pack_{key}"
    meta = pack / "index.json"
    if meta.exists():
        return pack, json.loads(meta.read_text())
    pack.mkdir(parents=True, exist_ok=True)
    rows, fg, off = [], [], 0
    with open(pack / "image.f16", "wb") as fi, open(pack / "label.u8", "wb") as fl:
        for s in series:
            d = np.load(cache_dir / f"{s}.npz")
            im, lb = d["image"].astype(np.float16), d["label"].astype(np.uint8)
            fi.write(np.ascontiguousarray(im).tobytes()); fl.write(np.ascontiguousarray(lb).tobytes())
            rows.append([off, *map(int, im.shape)]); off += im.size
            fg.append(np.nonzero((lb == C.VERT).any(axis=(1, 2)))[0].tolist())
    idx = {"series": list(series), "rows": rows, "fg": fg, "total": off}
    meta.write_text(json.dumps(idx))                       # written last: a crash mid-pack leaves no index
    return pack, idx


class SliceSampler(Dataset):
    """Random sagittal slices with random crops and in-plane flips (B0 augmentation = flips only).
    Reads from a memory-mapped pack (see pack_series); the memmaps are opened lazily in each worker."""

    def __init__(self, series, cfg, cache_dir=None):
        self.cfg = cfg
        self.pack, idx = pack_series(series, cache_dir)
        self.rows, self.fg_slices, self.total = idx["rows"], idx["fg"], idx["total"]
        self._im = self._lb = None

    def _vol(self, i):
        if self._im is None:
            self._im = np.memmap(self.pack / "image.f16", np.float16, "r", shape=(self.total,))
            self._lb = np.memmap(self.pack / "label.u8", np.uint8, "r", shape=(self.total,))
        off, L, S, P = self.rows[i]
        return (self._im[off:off + L * S * P].reshape(L, S, P), self._lb[off:off + L * S * P].reshape(L, S, P))

    def __len__(self):
        return self.cfg["iters_per_epoch"] * self.cfg["batch_size"]

    def __getitem__(self, _):
        i = random.randrange(len(self.rows))
        im, lb = self._vol(i)
        if random.random() < self.cfg["fg_prob"] and len(self.fg_slices[i]):
            z = int(random.choice(self.fg_slices[i]))
        else:
            z = random.randrange(im.shape[0])
        x, y = im[z].astype(np.float32), lb[z].astype(np.int64)
        ps = self.cfg["patch"]
        pad = [(0, max(0, ps - x.shape[0])), (0, max(0, ps - x.shape[1]))]
        x = np.pad(x, pad, constant_values=float(x.min())); y = np.pad(y, pad)
        a = random.randint(0, x.shape[0] - ps); b = random.randint(0, x.shape[1] - ps)
        x, y = x[a:a + ps, b:b + ps], y[a:a + ps, b:b + ps]
        for ax in (0, 1):
            if random.random() < 0.5:
                x, y = np.flip(x, ax), np.flip(y, ax)
        return torch.from_numpy(x.copy())[None], torch.from_numpy(y.copy())


def dice_ce_loss(logits, target):
    ce = F.cross_entropy(logits, target)
    p = logits.float().softmax(1)
    oh = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3)); denom = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = (2 * inter + 1e-5) / (denom + 1e-5)
    return ce + (1 - dice[1:].mean())


@torch.no_grad()
def predict_volume(model, image, device, batch=8):
    """image (L, S, P) -> class probabilities (n_classes, L, S, P); whole slices, padded to the U-Net divisor."""
    model.eval()
    div = model.divisor
    L, S, P = image.shape
    ps, pp = math.ceil(S / div) * div, math.ceil(P / div) * div
    x = np.full((L, ps, pp), float(image.min()), np.float32); x[:, :S, :P] = image
    out = []
    for i in range(0, L, batch):
        t = torch.from_numpy(x[i:i + batch])[:, None].to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            o = model(t)
        o = o[0] if isinstance(o, tuple) else o
        out.append(o.float().softmax(1)[:, :, :S, :P].cpu().numpy())
    return np.concatenate(out, 0).transpose(1, 0, 2, 3)


def _poly(epoch, total, lr):
    return lr * (1 - epoch / total) ** 0.9


def train(cfg, train_series, val_series, run_dir, cache_dir=None, log=print):
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D(base=cfg["base_ch"], levels=cfg["levels"]).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"], nesterov=True,
                          weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=cfg["amp"] and device.type == "cuda")
    start, best, hist = 0, -1.0, []
    ckpt = run_dir / "last.pt"
    if ckpt.exists():                                   # resume after a Colab disconnect
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        start, best, hist = st["epoch"] + 1, st["best"], st["hist"]
        log(f"resumed at epoch {start} (best val dice {best:.4f})")
    if start >= cfg["epochs"]:
        return run_dir

    loader = DataLoader(SliceSampler(train_series, cfg, cache_dir), batch_size=cfg["batch_size"],
                        num_workers=cfg["num_workers"], pin_memory=device.type == "cuda", drop_last=True)
    val_sel = val_series[: cfg["val_select"]]
    val_data = [load_cached(s, cache_dir)[:2] for s in val_sel]

    for epoch in range(start, cfg["epochs"]):
        for g in opt.param_groups:
            g["lr"] = _poly(epoch, cfg["epochs"], cfg["lr"])
        model.train(); t0 = time.time(); losses = []
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                loss = dice_ce_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt); scaler.update()
            losses.append(loss.item())
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "sec": round(time.time() - t0, 1)}
        if (epoch + 1) % cfg["val_every"] == 0 or epoch == cfg["epochs"] - 1:
            ds = [dice_per_class(lb, predict_volume(model, im, device).argmax(0)) for im, lb in val_data]
            row.update({k: float(np.mean([d[k] for d in ds])) for k in ds[0]})
            row["val_mean"] = float(np.mean([row[k] for k in C.CLASS_NAMES.values()]))
            if row["val_mean"] > best:
                best = row["val_mean"]; torch.save(model.state_dict(), run_dir / "best.pt")
        hist.append(row)
        log(json.dumps(row))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "hist": hist}, ckpt)
        with open(run_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in hist for k in r})); w.writeheader(); w.writerows(hist)
    return run_dir
