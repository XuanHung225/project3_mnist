import argparse
from pathlib import Path

from common import load_model, predict

EXT = {".png", ".jpg", ".jpeg"}


def collect(paths):
    files = []
    for a in paths:
        p = Path(a)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXT) if p.is_dir() else [p]
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Nhận diện chữ số viết tay bằng CNN")
    ap.add_argument("paths", nargs="+", help="file ảnh hoặc thư mục ảnh")
    ap.add_argument("--center", action="store_true", help="căn giữa chữ số kiểu MNIST")
    args = ap.parse_args()

    model = load_model()
    mode = "center" if args.center else "basic"
    for f in collect(args.paths):
        k, conf, probs = predict(model, f, mode)
        top = probs.topk(3)
        top3 = ", ".join(f"{int(i)} ({p:.1%})" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"{f.name}: dự đoán {k} (độ tin cậy {conf:.2%}) | top-3: {top3}")