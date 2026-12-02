import time

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from common import MEAN, ROOT, load_model

tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (0.3081,))])
test_set = datasets.MNIST(ROOT / "data", train=False, download=True, transform=tfm)
loader = DataLoader(test_set, batch_size=512)

model = load_model()
correct, t0 = 0, time.time()
with torch.no_grad():
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
print(f"Test accuracy (local, CPU): {correct / len(test_set):.4f}  ({correct}/{len(test_set)})")
print(f"Thời gian đánh giá 10.000 ảnh: {time.time() - t0:.2f} s")

x1 = test_set[0][0].unsqueeze(0)
with torch.no_grad():
    for _ in range(20):
        model(x1)
    t = time.time()
    for _ in range(200):
        model(x1)
print(f"Suy luận 1 ảnh (CPU, chưa tính tiền xử lý): {(time.time() - t) / 200 * 1000:.2f} ms")