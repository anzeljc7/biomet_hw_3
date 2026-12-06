"""Detekcija obrazov z Viola-Jones (OpenCV Haar kaskade)."""
import cv2
import numpy as np

# Brez OpenCL (GPU): pri vzporednem zaganjanju v več procesih zmanjka virov,
# poleg tega so rezultati na CPU deterministični. Ena nit na proces (vzporedimo s Pool).
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(1)

CASCADES = {
    "default": "haarcascade_frontalface_default.xml",
    "alt": "haarcascade_frontalface_alt.xml",
    "alt2": "haarcascade_frontalface_alt2.xml",
    "alt_tree": "haarcascade_frontalface_alt_tree.xml",
}

# Detekcijo poganjamo na pomanjšani sliki (hitrost); okvirje nato povečamo nazaj.
DETECT_SCALE = 0.5

_cache = {}


def make_detector(name="default"):
    if name not in _cache:
        path = cv2.data.haarcascades + CASCADES[name]
        det = cv2.CascadeClassifier(path)
        if det.empty():
            raise RuntimeError(f"Kaskade ni mogoče naložiti: {path}")
        _cache[name] = det
    return _cache[name]


def prepare(img_bgr):
    """Sivinska, pomanjšana slika z izenačenim histogramom (vhod za VJ)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    small = cv2.resize(gray, None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(small)


def _to_full(rects):
    return [tuple(int(round(v / DETECT_SCALE)) for v in r) for r in rects]


def detect(img_bgr, cascade="default", scale_factor=1.1, min_neighbors=5, min_size=64):
    """Vrne seznam okvirjev (x, y, w, h) v koordinatah originalne slike.

    min_size je v pikslih ORIGINALNE slike.
    """
    small = prepare(img_bgr)
    ms = max(1, int(min_size * DETECT_SCALE))
    rects = make_detector(cascade).detectMultiScale(
        small, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=(ms, ms))
    return _to_full(rects)


def detect_raw(img_bgr, cascade="default", scale_factor=1.1, min_size=64):
    """Surovi (nezdruženi) kandidati: minNeighbors=0. Vrne okvirje v pomanjšani sliki.

    Uporabno za hiter grid search: združevanje za različne minNeighbors
    naredimo naknadno z `group(raw, min_neighbors)`, kar je enako kot v OpenCV.
    """
    small = prepare(img_bgr)
    ms = max(1, int(min_size * DETECT_SCALE))
    rects = make_detector(cascade).detectMultiScale(
        small, scaleFactor=scale_factor, minNeighbors=0, minSize=(ms, ms))
    return np.asarray(rects, dtype=np.int32).reshape(-1, 4)


def group(raw, min_neighbors, min_size=None):
    """Združi surove kandidate tako kot detectMultiScale (groupRectangles, eps=0.2)."""
    raw = np.asarray(raw).reshape(-1, 4)
    if min_size is not None:
        raw = raw[raw[:, 2] >= int(min_size * DETECT_SCALE)]
    if len(raw) == 0:
        return []
    rects, _ = cv2.groupRectangles(raw.tolist(), min_neighbors, 0.2)
    return _to_full(rects)


def pick_face(dets):
    """Če je detekcij več, vzamemo največjo (glavni obraz). Brez detekcije: None."""
    if len(dets) == 0:
        return None
    return max(dets, key=lambda b: b[2] * b[3])


def calibrate_box(box, params):
    """Preslika VJ kvadrat v obliko GT okvirja (naučeno na train, glej s03).

    params = (dx, dy, sw, sh), vse relativno na širino VJ okvirja w.
    """
    x, y, w, h = box
    dx, dy, sw, sh = params
    return (int(round(x + dx * w)), int(round(y + dy * w)),
            int(round(sw * w)), int(round(sh * w)))
