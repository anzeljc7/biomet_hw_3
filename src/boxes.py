"""Delo z okvirji. Okvir je vedno (x, y, w, h): levi zgornji kot + širina + višina."""
import cv2


def clip_box(box, W, H):
    """Obreže okvir na meje slike velikosti W x H."""
    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))


def iou(a, b):
    """Intersection over Union = ploščina preseka / ploščina unije (0..1)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    # presek: prekrivanje po x in po y
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def draw_box(img, box, color, label=None, thickness=6):
    """Nariše okvir (in opcijsko napis) na kopijo slike. Barva v BGR."""
    out = img.copy()
    x, y, w, h = map(int, box)
    cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    if label:
        cv2.putText(out, label, (x, max(30, y - 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, color, 3, cv2.LINE_AA)
    return out


GREEN = (0, 200, 0)   # GT
RED = (0, 0, 230)     # detekcija
BLUE = (230, 120, 0)  # kalibrirana detekcija
