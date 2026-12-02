import sys
from collections import Counter
from pathlib import Path

from common import load_model, predict

folder = Path(sys.argv[1])
mode = "center" if "--center" in sys.argv else "basic"
model = load_model()

files = sorted(f for f in folder.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
ok, wrong = 0, Counter()
for f in files:
    true = int(f.stem.split("_")[0])
    pred, conf, _ = predict(model, f, mode)
    ok += pred == true
    if pred != true:
        wrong[(true, pred)] += 1
    print(f"{'OK ' if pred == true else 'SAI'} {f.name:<12} thực tế {true} | dự đoán {pred} | tin cậy {conf:.1%}")

print(f"\nChế độ: {mode} | Đúng {ok}/{len(files)} = {ok / len(files):.1%}")
if wrong:
    print("Các cặp nhầm (thực tế, dự đoán):", dict(wrong))