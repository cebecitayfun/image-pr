from pathlib import Path
import cv2
import numpy as np
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parent
IMG_PATH = ROOT / "Images" / "input_image.jpg"
OUT_DIR = ROOT / "Outputs"

def ensure_dirs():
    (ROOT / "Images").mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

def generate_sample_image(path: Path, w=900, h=600):
    x = np.linspace(0, 255, w, dtype=np.uint8)
    grad = np.tile(x, (h, 1))
    img = cv2.merge([grad, np.flipud(grad), grad])
    cv2.rectangle(img, (80, 80), (360, 260), (255, 255, 255), -1)
    cv2.circle(img, (620, 180), 110, (0, 0, 0), -1)
    cv2.line(img, (60, 520), (860, 340), (0, 0, 255), 6)
    cv2.putText(img, "EDGE LINK", (380, 520), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 0), 3, cv2.LINE_AA)
    cv2.imwrite(str(path), img)

def read_image_bgr(path: Path):
    if not path.exists():
        generate_sample_image(path)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Image could not be read: {path}")
    return img

def hstack_resize(imgs):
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

def main():
    ensure_dirs()
    img = read_image_bgr(IMG_PATH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Base edges
    edges = cv2.Canny(gray, 100, 200)

    # ---- LOCAL EDGE LINKING
    # Close small gaps -> connect nearby edge fragments
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    linked = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Skeletonize (thinning) to get cleaner linked edges
    linked_bool = (linked > 0)
    skel = skeletonize(linked_bool).astype(np.uint8) * 255

    local_grid = grid_2x2(gray, edges, linked, skel)
    cv2.imwrite(str(OUT_DIR / "t9_local_linking_grid.png"), local_grid)

    # ---- GLOBAL EDGE LINKING (Hough)
    # Link long line segments globally
    color = img.copy()
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=40,
        maxLineGap=20
    )

    if lines is not None:
        for (x1, y1, x2, y2) in lines[:, 0]:
            cv2.line(color, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imwrite(str(OUT_DIR / "t9_global_hough.png"), color)

    print("Saved outputs to:", OUT_DIR)

if __name__ == "__main__":
    main()
