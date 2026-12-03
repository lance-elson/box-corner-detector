"""

box_preprocess.py  --  preprocessing + augmentation for box-corner detection.
Note: The SAME Preprocessor is used for training and inference.

  load_image      EXIF-aware load (phone JPEGs are often stored rotated)
  Preprocessor    aspect-preserving letterbox + illumination normalisation
                  + ImageNet normalisation, plus keypoint <-> image mapping
  Augmenter       flip / scale / rotate / shift / perspective (keypoints
                  follow) + photometric (exposure, colour cast, blur, noise,
                  JPEG, resolution loss, lighting gradient)
  make_targets    Gaussian heatmap targets (visible-corner + hidden-corner)
  
"""
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
STRIDE = 4  # heatmap resolution = image size / STRIDE


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_image(src):
    """Open + apply EXIF orientation + RGB. Annotate keypoints in THIS frame."""
    img = src if isinstance(src, Image.Image) else Image.open(src)
    return ImageOps.exif_transpose(img).convert("RGB")


# --------------------------------------------------------------------------
# Homography helpers
# --------------------------------------------------------------------------
def find_homography(src, dst):
    """3x3 H with dst ~ H @ src, from 4 point pairs."""
    A, b = [], []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float)):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A), np.array(b))
    return np.append(h, 1.0).reshape(3, 3)


def apply_h(H, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def warp_image(img, H, size, fill=(114, 114, 114)):
    """Warp so that input point x lands at H(x). PIL wants output->input coeffs."""
    Hi = np.linalg.inv(H)
    Hi = Hi / Hi[2, 2]
    return img.transform((size, size), Image.PERSPECTIVE, tuple(Hi.flatten()[:8]),
                         Image.BILINEAR, fillcolor=tuple(fill))


# --------------------------------------------------------------------------
# Illumination normalisation
# --------------------------------------------------------------------------
def normalize_illumination(arr, wb_strength=0.5, clip_pct=1.0):
    """
    Partial gray-world white balance (kraft boxes are brown, so only 50%) +
    robust percentile contrast stretch. Removes the exposure / colour-cast
    differences between phone photos and the training data.
    """
    x = arr.astype(np.float32) / 255.0
    m = x.reshape(-1, 3).mean(0)
    gain = m.mean() / np.maximum(m, 1e-3)
    x = x * np.clip(1.0 + wb_strength * (gain - 1.0), 0.7, 1.4)
    lum = x.mean(-1)
    lo, hi = np.percentile(lum, [clip_pct, 100 - clip_pct])
    if hi - lo > 0.1:  # don't amplify noise in flat images
        x = (x - lo) / (hi - lo)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------
# Preprocessor (train + inference)
# --------------------------------------------------------------------------
@dataclass
class LetterboxMeta:
    scale: float
    pad_x: int
    pad_y: int
    orig_w: int
    orig_h: int
    size: int

    def to_original(self, pts):
        """Letterboxed-canvas coords -> original (EXIF-corrected) image coords."""
        return (np.asarray(pts, np.float32) - [self.pad_x, self.pad_y]) / self.scale


class Preprocessor:
    def __init__(self, size=256, normalize_light=True, fill=(114, 114, 114)):
        assert size % 32 == 0, "size must be divisible by 32"
        self.size, self.normalize_light, self.fill = size, normalize_light, fill

    def letterbox(self, img, pts=None):
        """Aspect-preserving resize + pad (NO squashing). -> canvas, pts, meta"""
        img = load_image(img)
        w, h = img.size
        s = self.size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        px, py = (self.size - nw) // 2, (self.size - nh) // 2
        canvas.paste(img.resize((nw, nh), Image.BICUBIC), (px, py))
        if pts is not None:
            pts = np.asarray(pts, np.float32) * s + np.array([px, py], np.float32)
        return canvas, pts, LetterboxMeta(s, px, py, w, h, self.size)

    def finalize(self, canvas):
        """PIL canvas -> float32 CHW network input (illumination + ImageNet norm)."""
        arr = np.asarray(canvas)
        if self.normalize_light:
            arr = normalize_illumination(arr)
        x = (arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def __call__(self, img, pts=None):
        canvas, pts, meta = self.letterbox(img, pts)
        return self.finalize(canvas), pts, meta


# --------------------------------------------------------------------------
# Augmentation
# --------------------------------------------------------------------------
class Augmenter:
    """
    __call__(img, pts, vis, rng) -> img, pts, vis   (img is a size x size PIL canvas)
    Keypoints are transformed with the image. `vis` is AND-ed with "inside frame".
    Horizontal flip is safe because corners are NOT identity-labelled.
    """

    def __init__(self, size, geometric=True, photometric=True, p_flip=0.5,
                 scale=(0.75, 1.2), rotate=15.0, shift=0.10, perspective=0.05):
        self.size, self.geometric, self.photometric = size, geometric, photometric
        self.p_flip, self.scale, self.rotate = p_flip, scale, rotate
        self.shift, self.perspective = shift, perspective

    def __call__(self, img, pts, vis, rng=None):
        rng = rng or np.random.default_rng()
        S = self.size
        pts = np.asarray(pts, np.float32).copy()
        vis = np.asarray(vis, bool).copy()
        if rng.random() < self.p_flip:
            img = ImageOps.mirror(img)
            pts[:, 0] = S - pts[:, 0]
        if self.geometric:
            img, pts = self._geometric(img, pts, rng)
        vis &= (pts[:, 0] >= 0) & (pts[:, 0] < S) & (pts[:, 1] >= 0) & (pts[:, 1] < S)
        if self.photometric:
            img = self._photometric(img, rng)
        return img, pts, vis

    def _geometric(self, img, pts, rng):
        S = self.size
        src = np.array([[0, 0], [S, 0], [S, S], [0, S]], float)
        c = np.array([S / 2, S / 2])
        s = np.exp(rng.uniform(np.log(self.scale[0]), np.log(self.scale[1])))
        th = np.deg2rad(rng.uniform(-self.rotate, self.rotate))
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        dst = (src - c) @ R.T * s + c + rng.uniform(-self.shift, self.shift, 2) * S
        dst += rng.normal(0, self.perspective * S, (4, 2))
        try:
            H = find_homography(src, dst)
            fill = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
            return warp_image(img, H, S, fill), apply_h(H, pts).astype(np.float32)
        except np.linalg.LinAlgError:
            return img, pts

    def _photometric(self, img, rng):
        S = self.size
        if rng.random() < 0.3:  # resolution loss (low-res phone / crop upsampled)
            n = max(8, int(S * rng.uniform(0.35, 0.8)))
            img = img.resize((n, n), Image.BILINEAR).resize((S, S), Image.BICUBIC)
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.55, 1.45))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.4))
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.4, 1.4))
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = arr * rng.uniform(0.9, 1.1, 3)                       # colour cast
        arr = np.clip(arr, 0, 1) ** rng.uniform(0.7, 1.4)          # gamma
        if rng.random() < 0.4:                                     # lighting gradient
            yy, xx = np.mgrid[0:S, 0:S] / S - 0.5
            a = rng.uniform(0, 2 * np.pi)
            arr = arr * (1 + rng.uniform(0.05, 0.35) * (xx * np.cos(a) + yy * np.sin(a)) * 2)[..., None]
        if rng.random() < 0.5:                                     # sensor noise
            arr = arr + rng.normal(0, rng.uniform(0.005, 0.04), arr.shape)
        img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
        if rng.random() < 0.4:                                     # defocus / motion-ish blur
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.6)))
        if rng.random() < 0.5:                                     # JPEG artefacts
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=int(rng.integers(30, 90)))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


# --------------------------------------------------------------------------
# Heatmap targets
# --------------------------------------------------------------------------
def make_targets(pts, hidden, vis, size, sigma=2.0):
    """
    pts (N,2) px, hidden (N,) bool, vis (N,) bool  ->  (2, size/STRIDE, size/STRIDE)
      channel 0: visible corners   (any number of peaks, order-agnostic)
      channel 1: the hidden corner (occluded vertex; resolves the cube's
                 "which vertex is near/far" ambiguity)
    Each Gaussian's nearest cell is forced to exactly 1.0 (the focal loss's
    positive pixel).
    """
    hs = size // STRIDE
    ys, xs = np.mgrid[0:hs, 0:hs].astype(np.float32)
    hm = np.zeros((2, hs, hs), np.float32)
    for k in range(len(pts)):
        if not vis[k]:
            continue
        ch = 1 if hidden[k] else 0
        cx, cy = pts[k, 0] / STRIDE - 0.5, pts[k, 1] / STRIDE - 0.5
        hm[ch] = np.maximum(hm[ch], np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2)))
        ix, iy = int(round(cx)), int(round(cy))
        if 0 <= ix < hs and 0 <= iy < hs:
            hm[ch, iy, ix] = 1.0
    return hm
