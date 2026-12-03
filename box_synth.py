"""

box_synth.py -- synthetic training images that look like a photo of a cardboard box on a noisy surface

Features:
  * Upright box + orbiting camera (azimuth 0-360, elevation 12-58 deg, small roll)
    instead of uniformly random 3D rotations (boxes sit on surfaces).
  * Box fills 45-92% of the frame (sometimes truncated), like a real photo.
  * Cardboard textures: fibre noise, corrugation, tape, seams, printed labels
    with circle logos / text bars / barcodes, darkened fold edges.
  * Per-face lighting + soft contact shadow, procedural backgrounds
    (gradients, planks, clutter) or real backgrounds via bg_files.
  * Labels: all 8 corners, plus flags for the HIDDEN corner(s): BB always, and BR or BL
    when only the top and one side face are visible

Preview Usage:
    python box_synth.py --out preview.png [--bg_dir my_backgrounds/]
    
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from box_preprocess import Augmenter, find_homography

# vertex i = (sx<<2)|(sy<<1)|sz ; x = width, y = UP, z = depth
FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
NORMALS = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]], float)
CANON = ["TF", "TL", "TR", "TB", "BF", "BL", "BR", "BB"]  # top-front/left/right/back, bottom-...


def _verts(d):
    return np.array([[(2 * ((i >> 2) & 1) - 1) * d[0], (2 * ((i >> 1) & 1) - 1) * d[1],
                      (2 * (i & 1) - 1) * d[2]] for i in range(8)], float)


def _smooth_noise(rng, w, h, cells):
    small = (rng.random((cells, cells)) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC), float) / 255.0


# --------------------------------------------------------------------------
# Pose / geometry
# --------------------------------------------------------------------------
def sample_pose(rng, S=256, max_tries=60):
    """Random upright-box pose. Returns dict with 2D corners and labels.
    hidden has 1 corner (BB) when 3 faces are visible, or 2 (BB + BR or BL) when only
    the top and one side face are visible."""
    for _ in range(max_tries):
        dims = rng.uniform(0.5, 1.5, 3)
        V = _verts(dims)
        az, el = rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(12, 58))
        cam = rng.uniform(3.5, 12) * dims.max() * np.array(
            [np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])
        f = rng.normal(0, 0.1, 3) * dims - cam
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        roll = np.deg2rad(rng.normal(0, 3.5))
        r, u = r * np.cos(roll) + u * np.sin(roll), -r * np.sin(roll) + u * np.cos(roll)

        rel = V - cam
        zc = rel @ f
        nx, ny = (rel @ r) / zc, -(rel @ u) / zc
        fill = rng.uniform(0.45, 0.92) if rng.random() > 0.12 else rng.uniform(0.95, 1.15)
        fpx = fill * S / max(np.ptp(nx), np.ptp(ny))
        off = rng.uniform(-0.08, 0.08, 2) * S
        pts = np.stack([fpx * nx + S / 2 + off[0] - fpx * (nx.min() + nx.max()) / 2,
                        fpx * ny + S / 2 + off[1] - fpx * (ny.min() + ny.max()) / 2], 1)

        face_c = np.array([V[q].mean(0) for q in FACES])
        vis_face = ((cam - face_c) * NORMALS).sum(1) > 0
        if not vis_face[3] or vis_face.sum() < 2:   # top must be visible; top + ONE side is allowed
            continue
        seen = np.zeros(8, bool)
        for fi in np.nonzero(vis_face)[0]:
            seen[FACES[fi]] = True
        hidden = ~seen
        if hidden.sum() not in (1, 2):
            continue

        # Canonical roles (must match the rule box_geometry applies):
        #  1 hidden corner  -> it is BB; TB sits above it, TF is TB's diagonal on the top face
        #  2 hidden corners -> TF = the lower (in image) of the two top vertices of the visible
        #                      side face; TB = its diagonal. TL/TR = remaining tops, left/right by x.
        top = [2, 3, 7, 6]
        hid_idx = np.nonzero(hidden)[0]
        if len(hid_idx) == 1:
            tb = int(hid_idx[0]) ^ 2
            tf = tb ^ 5
        else:
            tf = max([t for t in top if not hidden[t ^ 2]], key=lambda i: pts[i, 1])
            tb = tf ^ 5
        tl, tr = sorted([i for i in top if i not in (tf, tb)], key=lambda i: pts[i, 0])
        canon = np.array([tf, tl, tr, tb, tf ^ 2, tl ^ 2, tr ^ 2, tb ^ 2])
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < S) & (pts[:, 1] >= 0) & (pts[:, 1] < S)
        return dict(V=V, pts=pts.astype(np.float32), hidden=hidden, vis=inside, canon=canon,
                    vis_face=vis_face, cam=cam)
    raise RuntimeError("could not sample a valid pose")


# --------------------------------------------------------------------------
# Appearance
# --------------------------------------------------------------------------
def _box_color(rng):
    r = rng.random()
    if r < 0.65:
        base = np.array([172, 130, 88]) + rng.normal(0, 18, 3)          # kraft
    elif r < 0.80:
        base = np.array([200, 185, 160]) + rng.normal(0, 15, 3)         # light kraft
    elif r < 0.92:
        base = np.full(3, rng.uniform(190, 245)) + rng.normal(0, 5, 3)  # white / grey
    else:
        base = rng.uniform(40, 230, 3)                                  # coloured
    return np.clip(base, 0, 255)


def _face_texture(rng, w, h, base):
    arr = np.ones((h, w, 3)) * base
    arr *= (1 + 0.16 * (_smooth_noise(rng, w, h, int(rng.integers(3, 7))) - 0.5))[..., None]
    arr += rng.normal(0, rng.uniform(2, 6), (h, w, 1))
    if rng.random() < 0.4:  # corrugation
        per, ph = rng.uniform(3, 7), rng.uniform(0, 6.28)
        arr += (np.sin(np.arange(w) * 2 * np.pi / per + ph) * rng.uniform(1.5, 4))[None, :, None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    dark = tuple(int(c * 0.55) for c in base)
    light = tuple(int(min(255, c * 1.12 + 18)) for c in base)

    if rng.random() < 0.5:  # packing tape
        tw, x0 = int(rng.uniform(0.06, 0.14) * w), int(rng.uniform(0.25, 0.7) * w)
        d.rectangle([x0, 0, x0 + tw, h], fill=(int(rng.uniform(190, 235)),) * 3 if rng.random() < 0.6 else light)
    if rng.random() < 0.5:  # flap seam
        y = int(rng.uniform(0.35, 0.65) * h)
        d.line([0, y, w, y], fill=dark, width=max(1, h // 90))
    if rng.random() < 0.6:  # printed label
        lw, lh = int(rng.uniform(0.25, 0.55) * w), int(rng.uniform(0.2, 0.5) * h)
        x0, y0 = int(rng.uniform(0.05, 0.95 - lw / w) * w), int(rng.uniform(0.05, 0.95 - lh / h) * h)
        d.rectangle([x0, y0, x0 + lw, y0 + lh], fill=(int(rng.uniform(225, 250)),) * 3, outline=dark)
        kind = int(rng.integers(0, 3))
        if kind == 0:  # target / circle logo
            rad, cx, cy = min(lw, lh) * 0.3, x0 + lw / 2, y0 + lh / 2
            col = tuple(int(v) for v in rng.choice([[200, 30, 40], [30, 60, 170], [30, 130, 60], [20, 20, 20]]))
            for k, fillc in ((1.0, col), (0.62, (240, 240, 240)), (0.28, col)):
                d.ellipse([cx - rad * k, cy - rad * k, cx + rad * k, cy + rad * k], fill=fillc)
        elif kind == 1:  # text lines
            for j in range(int(rng.integers(3, 7))):
                yy = y0 + (j + 1) * lh / 8
                d.line([x0 + lw * 0.08, yy, x0 + lw * rng.uniform(0.5, 0.92), yy],
                       fill=(40, 40, 40), width=max(1, lh // 30))
        else:  # barcode
            x = x0 + lw * 0.1
            while x < x0 + lw * 0.9:
                bw = rng.uniform(1, 4)
                d.rectangle([x, y0 + lh * 0.2, x + bw, y0 + lh * 0.8], fill=(20, 20, 20))
                x += bw * rng.uniform(1.5, 3)
    d.rectangle([0, 0, w - 1, h - 1], outline=dark, width=max(1, int(min(w, h) * 0.012)))  # fold edges
    return img


def _background(rng, S, bg_files):
    if bg_files and rng.random() < 0.7:  # real backgrounds if provided (best option)
        im = Image.open(bg_files[int(rng.integers(len(bg_files)))]).convert("RGB")
        w, h = im.size
        c = int(min(w, h) * rng.uniform(0.4, 1.0))
        x0, y0 = int(rng.integers(0, w - c + 1)), int(rng.integers(0, h - c + 1))
        return im.crop((x0, y0, x0 + c, y0 + c)).resize((S, S), Image.BICUBIC)

    c1, c2 = rng.uniform(30, 245, 3), rng.uniform(30, 245, 3)
    sat = rng.uniform(0.0, 1.0) ** 1.5  # most real backgrounds are fairly neutral
    c1, c2 = c1.mean() + (c1 - c1.mean()) * sat, c2.mean() + (c2 - c2.mean()) * sat
    ang = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:S, 0:S] / S
    t = np.clip((xx - .5) * np.cos(ang) + (yy - .5) * np.sin(ang) + .5, 0, 1)[..., None]
    arr = (c1 * (1 - t) + c2 * t) * (1 + 0.25 * (_smooth_noise(rng, S, S, int(rng.integers(2, 6))) - 0.5))[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    if rng.random() < 0.35:  # floor planks / tile lines
        a = rng.uniform(0, np.pi)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        gap = S / rng.integers(4, 12)
        for k in range(-20, 21):
            p = np.array([S / 2, S / 2]) + n * k * gap
            d.line([tuple(p - u * S), tuple(p + u * S)], fill=(0, 0, 0, int(rng.uniform(30, 90))), width=2)
    for _ in range(int(rng.integers(0, 5))):  # clutter
        w_, h_ = rng.uniform(0.05, 0.3, 2) * S
        x0, y0 = rng.uniform(0, S - w_), rng.uniform(0, S - h_)
        col = tuple(int(v) for v in rng.uniform(20, 240, 3)) + (int(rng.uniform(120, 255)),)
        (d.ellipse if rng.random() < 0.5 else d.rectangle)([x0, y0, x0 + w_, y0 + h_], fill=col)
    return img


# --------------------------------------------------------------------------
# Full sample
# --------------------------------------------------------------------------
def sample_box(rng, S=256, bg_files=None):
    """-> PIL image (S x S), pts (8,2), hidden (8,) bool (1 or 2 True), vis (8,) bool, canon (8,) int"""
    P = sample_pose(rng, S)
    V, pts = P["V"], P["pts"]
    canvas = _background(rng, S, bg_files)

    # soft contact shadow under the bottom face
    foot = pts[[0, 1, 5, 4]]
    c = foot.mean(0)
    shift = rng.uniform(0.02, 0.08) * S * np.array([np.cos(a := rng.uniform(0, 6.28)), np.sin(a)])
    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).polygon([tuple(p) for p in (foot - c) * rng.uniform(1.05, 1.3) + c + shift],
                              fill=int(rng.uniform(70, 150)))
    canvas.paste((0, 0, 0), (0, 0, S, S), m.filter(ImageFilter.GaussianBlur(S * rng.uniform(0.01, 0.03))))

    base = _box_color(rng)
    L = np.array([rng.normal(0, 0.6), rng.uniform(0.5, 1.2), rng.normal(0, 0.6)])
    L /= np.linalg.norm(L)
    for fi in np.nonzero(P["vis_face"])[0]:
        q = FACES[fi]
        la, lb = np.linalg.norm(V[q[1]] - V[q[0]]), np.linalg.norm(V[q[3]] - V[q[0]])
        sc = 200 / max(la, lb)
        tw, th = max(24, int(la * sc)), max(24, int(lb * sc))
        tex = _face_texture(rng, tw, th, base)
        tex = ImageEnhance.Brightness(tex).enhance(1.1 * (0.55 + 0.45 * max(0.0, NORMALS[fi] @ L)))
        quad = pts[q]
        Hm = find_homography(quad, [(0, 0), (tw, 0), (tw, th), (0, th)])  # image -> texture
        warped = tex.transform((S, S), Image.PERSPECTIVE, tuple((Hm / Hm[2, 2]).flatten()[:8]), Image.BILINEAR)
        mask = Image.new("L", (S, S), 0)
        ImageDraw.Draw(mask).polygon([tuple(p) for p in quad], fill=255)
        canvas.paste(warped, (0, 0), mask.filter(ImageFilter.GaussianBlur(0.6)))
        ImageDraw.Draw(canvas).line([tuple(p) for p in quad] + [tuple(quad[0])],
                                    fill=tuple(int(v * 0.5) for v in base), width=1)
    return canvas, pts, P["hidden"], P["vis"], P["canon"]


# --------------------------------------------------------------------------
# Preview sheet (labels drawn): python box_synth.py --out preview.png
# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth_preview.png")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--bg_dir", default=None)
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    bgs = sorted(glob.glob(os.path.join(a.bg_dir, "*.*"))) if a.bg_dir else None
    aug = Augmenter(a.size, geometric=False)
    cols = 4
    sheet = Image.new("RGB", (cols * a.size, ((a.n + cols - 1) // cols) * a.size))
    for i in range(a.n):
        rng = np.random.default_rng(i)
        img, pts, hid, vis, canon = sample_box(rng, a.size, bgs)
        img, pts, vis = aug(img, pts, vis, rng)
        dr = ImageDraw.Draw(img)
        for k, (x, y) in enumerate(pts):
            dr.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 0, 0) if hid[k] else (0, 255, 0), width=2)
        sheet.paste(img, ((i % cols) * a.size, (i // cols) * a.size))
    sheet.save(a.out)
    print("saved", a.out, "(green = visible corner, red = hidden corner)")
