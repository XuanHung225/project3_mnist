from torchvision import datasets

from common import ROOT

ds = datasets.MNIST(ROOT / "data", train=False, download=True)   # ảnh PIL gốc
out = ROOT / "samples" / "mnist"
out.mkdir(parents=True, exist_ok=True)

seen = {}
for img, label in ds:
    n = seen.get(label, 0)
    if n < 2:
        img.save(out / f"{label}_{n + 1:02d}.png")
        seen[label] = n + 1
    if len(seen) == 10 and all(v >= 2 for v in seen.values()):
        break
print("Đã lưu", sum(seen.values()), "ảnh vào", out)