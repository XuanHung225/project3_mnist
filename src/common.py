from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from model import MnistCNN

ROOT = Path(__file__).resolve().parent.parent
MEAN, STD = 0.1307, 0.3081


def load_model():
    model = MnistCNN()
    state = torch.load(ROOT / "model" / "mnist_cnn.pt", map_location="cpu")
    model.load_state_dict(state)
    return model.eval()


def _open_gray(path):
    img = Image.open(path)
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA"))   # nền trong suốt -> nền trắng
    return img.convert("L")


def _white_on_black(img):
    # MNIST là chữ trắng trên nền đen; ảnh nền sáng thì đảo màu
    return ImageOps.invert(img) if np.array(img).mean() > 127 else img


def _to_mnist_style(img):
    """Cắt sát chữ số, thu về cạnh dài 20 px, đặt vào khung 28x28, dời trọng tâm về giữa."""
    a = np.array(img, dtype=np.float32)
    ys, xs = np.nonzero(a > 30)
    if len(xs) == 0:
        return img.resize((28, 28), Image.LANCZOS)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = Image.fromarray(a.astype(np.uint8)).resize((nw, nh), Image.LANCZOS)
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top:top + nh, left:left + nw] = np.array(small, dtype=np.float32)
    total = canvas.sum()
    cy = (canvas.sum(axis=1) * np.arange(28)).sum() / total
    cx = (canvas.sum(axis=0) * np.arange(28)).sum() / total
    dy = int(np.clip(round(14 - cy), -4, 4))
    dx = int(np.clip(round(14 - cx), -4, 4))
    canvas = np.roll(canvas, (dy, dx), axis=(0, 1))
    return Image.fromarray(canvas.astype(np.uint8))

'''
def preprocess(path, mode="basic"):
    img = _open_gray(path)
    if mode == "center":
        img = ImageOps.autocontrast(img, cutoff=1)
    img = _white_on_black(img)
    img = _to_mnist_style(img) if mode == "center" else img.resize((28, 28), Image.LANCZOS)
    x = torch.tensor(np.array(img), dtype=torch.float32) / 255.0
    x = (x - MEAN) / STD
    return x.unsqueeze(0).unsqueeze(0)          # 1x1x28x28
'''

def preprocess_pil(img, mode="basic"):
    """img: ảnh PIL chế độ 'L'. Trả về tensor 1x1x28x28 đã chuẩn hóa."""
    if mode == "center":
        img = ImageOps.autocontrast(img, cutoff=1)
    img = _white_on_black(img)
    img = _to_mnist_style(img) if mode == "center" else img.resize((28, 28), Image.LANCZOS)
    x = torch.tensor(np.array(img), dtype=torch.float32) / 255.0
    x = (x - MEAN) / STD
    return x.unsqueeze(0).unsqueeze(0)


def preprocess(path, mode="basic"):
    return preprocess_pil(_open_gray(path), mode)

def predict(model, path, mode="basic"):
    with torch.no_grad():
        probs = torch.softmax(model(preprocess(path, mode)), dim=1)[0]
    k = int(probs.argmax())
    return k, float(probs[k]), probs