"""

Box-corner heatmap detector.

Dependencies: box_preprocess.py, box_synth.py, box_geometry.py (same folder), torch,
torchvision, scipy, Pillow, numpy.

Usage
  # 1. look at the training data first (no torch needed)
  python box_synth.py --out preview.png

  # 2. pretrain on realistic synthetic data (add --bg_dir for real backgrounds)
  python box_corner_heatmap.py train --epochs 40 --synth 6000 --bg_dir backgrounds/

  # 3. fine-tune on 50-300 labeled photos of REAL box
  python box_corner_heatmap.py train --data annotations.json --init box_v2.pt \
         --epochs 40 --lr 3e-4 --synth 1500 --real_repeat 8 --ckpt box_v2.pt

  # 4. inference
  python box_corner_heatmap predict --image photo.jpg --ckpt box.pt

annotations.json:
  [{"image": "a.jpg",
    "keypoints": [[x, y, hidden], ...]}, ...]
  * pixel coords in the EXIF-CORRECTED image (what a photo viewer shows)
  * 8 corners in ANY order; hidden = 1 for each occluded vertex (usually 1; 2 when only the
    top + one side face are visible), else 0 (or omit)
  * [-1, -1] for a corner you cannot place (it is simply not supervised)
  
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import ImageDraw
from scipy.optimize import linear_sum_assignment
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from box_geometry import ALL_EDGES, CANON, hidden_edges, order_corners
from box_preprocess import STRIDE, Augmenter, Preprocessor, load_image, make_targets
from box_synth import sample_box


# --------------------------------------------------------------------------
# Datasets (both return the same tuple)
# --------------------------------------------------------------------------
def _pack(canvas, pts, hidden, vis, pre, sigma):
    return (torch.from_numpy(pre.finalize(canvas)),
            torch.from_numpy(make_targets(pts, hidden, vis, pre.size, sigma)),
            torch.from_numpy(np.asarray(pts, np.float32)),
            torch.from_numpy(np.asarray(vis, bool)),
            torch.from_numpy(np.asarray(hidden, bool)))


class SynthDataset(Dataset):
    def __init__(self, n, pre, aug=None, bg_files=None, fixed_seed=None, sigma=2.0):
        self.n, self.pre, self.aug, self.bg, self.seed, self.sigma = n, pre, aug, bg_files, fixed_seed, sigma

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        img, pts, hidden, vis, _ = sample_box(rng, self.pre.size, self.bg)
        if self.aug:
            img, pts, vis = self.aug(img, pts, vis, rng)
        return _pack(img, pts, hidden, vis, self.pre, self.sigma)


class RealDataset(Dataset):
    def __init__(self, ann_file, pre, aug=None, sigma=2.0):
        with open(ann_file) as f:
            self.items = json.load(f)
        self.root = os.path.dirname(os.path.abspath(ann_file))
        self.pre, self.aug, self.sigma = pre, aug, sigma

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        path = it["image"] if os.path.isabs(it["image"]) else os.path.join(self.root, it["image"])
        kp = np.array([(k + [0])[:3] for k in it["keypoints"]], np.float32)   # x, y, hidden
        labelled = (kp[:, 0] >= 0) & (kp[:, 1] >= 0)
        canvas, pts, _ = self.pre.letterbox(load_image(path), kp[:, :2])
        hidden, vis = kp[:, 2] > 0.5, labelled.copy()
        rng = np.random.default_rng()
        if self.aug:
            canvas, pts, vis = self.aug(canvas, pts, vis, rng)
            vis &= labelled
        else:
            S = self.pre.size
            vis &= (pts[:, 0] >= 0) & (pts[:, 0] < S) & (pts[:, 1] >= 0) & (pts[:, 1] < S)
        return _pack(canvas, pts, hidden, vis, self.pre, self.sigma)


# --------------------------------------------------------------------------
# Model: ImageNet-pretrained ResNet-18 encoder + U-Net decoder, output stride 4
# --------------------------------------------------------------------------
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))


class UpBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = conv_block(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class CornerNet(nn.Module):
    """out channels: 0 = visible corners, 1 = hidden corner (logits)."""

    def __init__(self, pretrained=True, out_ch=2):
        super().__init__()
        import torchvision
        r = None
        try:
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet18(weights=w)
        except Exception as e:  # offline etc.
            print(f"[warn] could not load pretrained weights ({e}); using random init")
            r = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)   # /2
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 /8 /16 /32
        self.up3 = UpBlock(512, 256, 256)
        self.up2 = UpBlock(256, 128, 128)
        self.up1 = UpBlock(128, 64, 64)
        self.head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, out_ch, 1))
        self.head[-1].bias.data.fill_(-2.19)   # prior p=0.1 -> stable focal-loss start

    def backbone_params(self):
        mods = [self.stem, self.l1, self.l2, self.l3, self.l4]
        return [p for m in mods for p in m.parameters()]

    def forward(self, x):
        f1 = self.l1(self.pool(self.stem(x)))
        f2 = self.l2(f1)
        f3 = self.l3(f2)
        f4 = self.l4(f3)
        d = self.up1(self.up2(self.up3(f4, f3), f2), f1)
        return self.head(d)    # (B, 2, H/4, W/4)


# --------------------------------------------------------------------------
# Loss: CornerNet-style penalty-reduced focal loss
# --------------------------------------------------------------------------
def focal_heatmap_loss(logits, target, alpha=2.0, beta=4.0):
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1.0).float()
    pos_loss = -((1 - p) ** alpha) * torch.log(p) * pos
    neg_loss = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


# --------------------------------------------------------------------------
# Decoding: NMS + top-k peaks + 3x3 sub-pixel centroid
# --------------------------------------------------------------------------
def decode_peaks(prob, n_peaks, nms_kernel=3):
    """prob (B,H,W) in [0,1] -> coords (B,n,2) in input pixels, scores (B,n)."""
    B, H, W = prob.shape
    p = prob.unsqueeze(1)
    keep = (F.max_pool2d(p, nms_kernel, 1, nms_kernel // 2) == p).float()
    scores, idx = (p * keep).view(B, -1).topk(n_peaks, dim=1)                   # (B,n)

    patches = F.unfold(F.pad(p, (1, 1, 1, 1)), 3)                               # (B,9,H*W)
    sel = patches.gather(2, idx.unsqueeze(1).expand(-1, 9, -1)).clamp(min=0)    # (B,9,n)
    dy = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=prob.device).float().view(1, 9, 1)
    dx = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=prob.device).float().view(1, 9, 1)
    wsum = sel.sum(1).clamp(min=1e-6)
    ys = (idx // W).float() + (sel * dy).sum(1) / wsum
    xs = (idx % W).float() + (sel * dx).sum(1) / wsum
    return torch.stack([(xs + 0.5) * STRIDE, (ys + 0.5) * STRIDE], -1), scores


def decode_box(prob):
    """prob (B,2,H,W) -> vis (B,7,2), vis_scores (B,7), hid (B,2,2), hid_scores (B,2); sorted by score."""
    v, vs = decode_peaks(prob[:, 0], 7)
    h, hs = decode_peaks(prob[:, 1], 2)
    return v, vs, h, hs


def select_corners(vis, vs, hid, hs, hidden_thr=0.3):
    """
    One image (numpy). Always 1 hidden corner (BB); a 2nd (BR/BL) if its peak
    score >= hidden_thr, in which case only 6 visible corners are kept.
    -> pts (8,2) [visible..., hidden...], scores (8,), n_hidden
    """
    n_hidden = 2 if hs[1] >= hidden_thr else 1
    n_vis = 8 - n_hidden
    return (np.vstack([vis[:n_vis], hid[:n_hidden]]),
            np.concatenate([vs[:n_vis], hs[:n_hidden]]), n_hidden)


# --------------------------------------------------------------------------
# Evaluation (Hungarian matching because corners are order-agnostic)
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, n, errs = 0.0, 0, []
    for img, hm, kps, vis, hidden in loader:
        logits = model(img.to(device))
        loss_sum += focal_heatmap_loss(logits, hm.to(device)).item() * len(img)
        n += len(img)
        v, _, h, _ = decode_box(torch.sigmoid(logits.float()))
        pred = torch.cat([v, h], 1).cpu().numpy()      # 9 candidates; Hungarian picks the best per GT
        for b in range(len(img)):
            g = kps[b][vis[b]].numpy()
            if len(g) == 0:
                continue
            d = np.linalg.norm(pred[b][:, None] - g[None], axis=-1)
            r, c = linear_sum_assignment(d)
            errs.extend(d[r, c].tolist())
    errs = np.array(errs) if errs else np.array([0.0])
    return loss_sum / max(n, 1), float(errs.mean()), float((errs < 5).mean()), float((errs < 10).mean())


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    pre = Preprocessor(args.size)
    bg_files = sorted(glob.glob(os.path.join(args.bg_dir, "*.*"))) if args.bg_dir else None
    synth_aug = Augmenter(args.size, geometric=False)    # synth already varies pose; add photometric + flip
    real_aug = Augmenter(args.size, geometric=True)

    sets = []
    if args.data:
        real_tr = RealDataset(args.data, pre, real_aug, args.sigma)
        real_va = RealDataset(args.data, pre, None, args.sigma)
        perm = np.random.default_rng(0).permutation(len(real_tr)).tolist()
        n_val = max(1, int(0.15 * len(perm)))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
        sets += [Subset(real_tr, tr_idx)] * args.real_repeat
        val_set = Subset(real_va, va_idx)
        print(f"real photos: {len(tr_idx)} train / {n_val} val (x{args.real_repeat} oversampling)")
    if args.synth > 0:
        sets.append(SynthDataset(args.synth, pre, synth_aug, bg_files, sigma=args.sigma))
    if not args.data:
        val_set = SynthDataset(400, pre, None, bg_files, fixed_seed=12345, sigma=args.sigma)

    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    tl = DataLoader(ConcatDataset(sets), args.batch, shuffle=True, drop_last=True, **kw)
    vl = DataLoader(val_set, args.batch, **kw)

    model = CornerNet(pretrained=not args.no_pretrained).to(device)
    if args.init:
        ck = torch.load(args.init, map_location=device)
        print("init from", args.init, model.load_state_dict(ck["model"], strict=False))

    bb = set(id(p) for p in model.backbone_params())
    groups = [{"params": [p for p in model.parameters() if id(p) in bb], "lr": args.lr * args.bb_lr_mult},
              {"params": [p for p in model.parameters() if id(p) not in bb], "lr": args.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[args.lr * args.bb_lr_mult, args.lr], total_steps=args.epochs * len(tl), pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = 1e9
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for img, hm, *_ in tl:
            img, hm = img.to(device, non_blocking=True), hm.to(device, non_blocking=True)
            with torch.autocast("cuda" if use_amp else "cpu", enabled=use_amp):
                logits = model(img)
            loss = focal_heatmap_loss(logits, hm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        vloss, err, p5, p10 = evaluate(model, vl, device)
        print(f"epoch {ep:3d} | train {run / len(tl):.4f} | val {vloss:.4f} | "
              f"err {err:5.2f}px | <5px {p5 * 100:5.1f}% | <10px {p10 * 100:5.1f}%")
        if err < best:
            best = err
            torch.save({"model": model.state_dict(), "size": args.size}, args.ckpt)
    print(f"best val mean error {best:.2f}px (at {args.size}px input) -> {args.ckpt}")


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def save_corners_csv(path, pts, scores, ordered=None, n_hidden=1):
    """
    Write corners to CSV: corner,x,y,score,hidden  (original-image pixel coords).
    pts (8,2): unordered peaks, visible first then the n_hidden hidden ones.
    ordered (8,2) in CANON order, or None -> rows are named P0..P7 instead.
    """
    first_hidden = 8 - n_hidden
    rows = []
    for i in range(8):
        if ordered is not None:
            p = ordered[i]
            j = int(np.argmin(np.linalg.norm(pts - p, axis=1)))   # find its score / hidden flag
            rows.append((CANON[i], p[0], p[1], scores[j], int(j >= first_hidden)))
        else:
            rows.append((f"P{i}", pts[i, 0], pts[i, 1], scores[i], int(i >= first_hidden)))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["corner", "x", "y", "score", "hidden"])
        for name, x, y, sc, h in rows:
            w.writerow([name, f"{x:.2f}", f"{y:.2f}", f"{sc:.3f}", h])


@torch.no_grad()
def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    size = ck["size"]
    model = CornerNet(pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    pre = Preprocessor(size)
    img = load_image(args.image)                       # EXIF-corrected, same as training
    chw, _, meta = pre(img)
    x = torch.from_numpy(chw).unsqueeze(0).to(device)
    prob = torch.sigmoid(model(x))
    if not args.no_tta:                                # horizontal-flip TTA (trained with flips)
        prob = 0.5 * (prob + torch.sigmoid(model(x.flip(-1))).flip(-1))

    v, vs, h, hs = decode_box(prob)
    pts_lb, scores, n_hidden = select_corners(v[0].cpu().numpy(), vs[0].cpu().numpy(),
                                              h[0].cpu().numpy(), hs[0].cpu().numpy(), args.hidden_thr)
    pts = meta.to_original(pts_lb)                     # back to original image pixels
    low = scores < args.min_conf
    if low.any():
        print(f"[warn] {int(low.sum())} corner(s) below confidence {args.min_conf}: {scores.round(2).tolist()}")

    n_vis = 8 - n_hidden
    ordered, hidden_roles = order_corners(pts[:n_vis], pts[n_vis:])
    out = {"corners_unordered": pts.tolist(), "scores": scores.tolist(), "n_hidden": n_hidden,
           "corners_ordered": None if ordered is None else dict(zip(CANON, ordered.tolist())),
           "hidden_corners": None if ordered is None else [CANON[r] for r in hidden_roles]}
    if ordered is None:
        print("[info] could not order corners; returning unordered points (hidden ones last)")
    else:
        print("hidden corners:", ", ".join(CANON[r] for r in hidden_roles))
        for name, (px, py) in zip(CANON, ordered):
            print(f"{name}: x={px:7.1f} y={py:7.1f}")

    im = img.copy()
    dr = ImageDraw.Draw(im)
    r = max(4, max(im.size) // 120)
    lw = max(1, r // 2)
    if ordered is not None:
        hid_e = hidden_edges(hidden_roles)
        for a, b in ALL_EDGES:                         # edges touching a hidden corner: thin blue
            hid = (a, b) in hid_e
            dr.line([tuple(ordered[a]), tuple(ordered[b])],
                    fill=(80, 160, 255) if hid else (0, 255, 0), width=max(1, lw // 2) if hid else lw)
    shown = ordered if ordered is not None else pts
    for i, (px, py) in enumerate(shown):
        hid = (i in hidden_roles) if ordered is not None else (i >= n_vis)
        dr.ellipse([px - r, py - r, px + r, py + r], outline=(255, 60, 60) if hid else (255, 255, 0), width=lw)
        dr.text((px + r + 2, py - r), CANON[i] if ordered is not None else str(i), fill=(255, 255, 255))
    im.save(args.out)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(out, f, indent=2)
    csv_path = args.csv or os.path.splitext(args.out)[0] + ".csv"
    save_corners_csv(csv_path, pts, scores, ordered, n_hidden)
    print("saved", args.out, "and", csv_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", default=None, help="annotations.json of real photos")
    t.add_argument("--bg_dir", default=None, help="folder of real background photos for synthetic data")
    t.add_argument("--init", default=None, help="checkpoint to fine-tune from")
    t.add_argument("--size", type=int, default=256, help="input size, multiple of 32 (try 320/384)")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--bb_lr_mult", type=float, default=0.3, help="backbone LR multiplier")
    t.add_argument("--sigma", type=float, default=2.0, help="gaussian std in heatmap cells")
    t.add_argument("--synth", type=int, default=6000, help="synthetic samples per epoch (fresh each epoch)")
    t.add_argument("--real_repeat", type=int, default=8, help="oversample real photos this many times")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--no_pretrained", action="store_true")
    t.add_argument("--ckpt", default="box_v2.pt")
    t.set_defaults(fn=train)

    q = sub.add_parser("predict")
    q.add_argument("--image", required=True)
    q.add_argument("--ckpt", default="box_v2.pt")
    q.add_argument("--out", default="prediction.png")
    q.add_argument("--min_conf", type=float, default=0.3)
    q.add_argument("--hidden_thr", type=float, default=0.3,
                   help="score needed to accept a 2nd hidden corner (BR/BL)")
    q.add_argument("--no_tta", action="store_true")
    q.add_argument("--csv", default=None, help="CSV output path (default: <out>.csv)")
    q.set_defaults(fn=predict)

    a = ap.parse_args()
    a.fn(a)
