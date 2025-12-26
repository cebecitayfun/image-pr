import os
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMG_PATH = ROOT / "Images" / "input_image.jpg"
OUT_DIR = ROOT / "Outputs"

def ensure_dirs():
    (ROOT / "Images").mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

def generate_sample_image(path: Path, w=900, h=600):
    # Gradient + shapes -> topic1 çıktıları net görünsün
    x = np.linspace(0, 255, w, dtype=np.uint8)
    grad = np.tile(x, (h, 1))
    img = cv2.merge([grad, np.flipud(grad), grad])

    cv2.rectangle(img, (60, 60), (340, 260), (255, 255, 255), -1)
    cv2.circle(img, (600, 180), 110, (0, 0, 0), -1)
    cv2.line(img, (50, 520), (850, 340), (0, 0, 255), 6)
    cv2.putText(img, "IP PROJECT", (380, 520), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 0), 3, cv2.LINE_AA)

    cv2.imwrite(str(path), img)

def read_image_bgr(path: Path):
    if not path.exists():
        generate_sample_image(path)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Image could not be read: {path}")
    return img

def to_gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

def save(path: Path, img):
    cv2.imwrite(str(path), img)

def hstack_resize(imgs):
    # hepsini aynı yüksekliğe getir, yatay birleştir
    h = min(i.shape[0] for i in imgs)
    resized = []
    for im in imgs:
        w = int(im.shape[1] * (h / im.shape[0]))
        resized.append(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA))
    return cv2.hconcat(resized)

def vstack_resize(imgs):
    w = min(i.shape[1] for i in imgs)
    resized = []
    for im in imgs:
        h = int(im.shape[0] * (w / im.shape[1]))
        resized.append(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA))
    return cv2.vconcat(resized)

def grid_2x2(a, b, c, d):
    top = hstack_resize([a, b])
    bot = hstack_resize([c, d])
    return vstack_resize([top, bot])

def quantize_levels(gray, n_levels: int):
    gray_f = gray.astype(np.float32)
    q = np.floor(gray_f / 256.0 * n_levels)
    out = (q * (256.0 / n_levels)).clip(0, 255).astype(np.uint8)
    return out

def main():
    ensure_dirs()
    img = read_image_bgr(IMG_PATH)
    gray = to_gray(img)

    # ---- (A) Acquisition & Representation info
    print("=== Acquisition & Representation ===")
    print("Path :", IMG_PATH)
    print("Shape:", img.shape, "(H,W,C)")
    print("Dtype:", img.dtype)

    b, g, r = cv2.split(img)
    rep_grid = grid_2x2(gray, r, g, b)
    save(OUT_DIR / "t1_representation_grid.png", rep_grid)

    # ---- (B) Image Brightness
    brighter = cv2.add(gray, 40)
    darker = cv2.subtract(gray, 40)
    bright_row = hstack_resize([gray, brighter, darker])
    save(OUT_DIR / "t1_brightness.png", bright_row)

    # ---- (C) Sampling & Quantisation
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
    sampled_back = cv2.resize(small, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    quant8 = quantize_levels(gray, 8)
    sq_row = hstack_resize([gray, sampled_back, quant8])
    save(OUT_DIR / "t1_sampling_quantisation.png", sq_row)

    # ---- (D) Spatial Resolution (0.5x, 0.25x, 0.125x -> back)
    def down_up(scale):
        d = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        u = cv2.resize(d, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        return u

    r05 = down_up(0.5)
    r025 = down_up(0.25)
    r0125 = down_up(0.125)
    spatial_grid = grid_2x2(gray, r05, r025, r0125)
    save(OUT_DIR / "t1_spatial_resolution.png", spatial_grid)

    # ---- (E) Intensity Level Resolution (256,32,8,4)
    i256 = quantize_levels(gray, 256)
    i32  = quantize_levels(gray, 32)
    i8   = quantize_levels(gray, 8)
    i4   = quantize_levels(gray, 4)
    intensity_grid = grid_2x2(i256, i32, i8, i4)
    save(OUT_DIR / "t1_intensity_levels.png", intensity_grid)

    # ---- (F) Interpolation (scale up)
    scale = 2.0
    nn  = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    lin = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    cub = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    interp_row = hstack_resize([nn, lin, cub])
    save(OUT_DIR / "t1_interpolation.png", interp_row)

    print("\nSaved outputs to:", OUT_DIR)

if __name__ == "__main__":
    main()
