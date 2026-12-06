"""Izrez in normalizacija vhodnih slik za ekstraktorje značilk."""
import cv2

from src.boxes import clip_box

GRAY_SIZE = 128   # ročne značilke (LBP, HOG, DSIFT)
CNN_SIZE = 160    # FaceNet


def crop(img, box):
    """Izreže okvir (x, y, w, h), obrezan na meje slike. box=None -> cela slika."""
    if box is None:
        return img
    H, W = img.shape[:2]
    x, y, w, h = clip_box(box, W, H)
    return img[y:y + h, x:x + w]


def to_gray(img_bgr, size=GRAY_SIZE):
    """Sivinska, kvadratna size x size slika z izenačenim histogramom."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(g)


def to_rgb(img_bgr, size=CNN_SIZE):
    """RGB size x size (CNN pričakuje RGB, OpenCV bere BGR)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
