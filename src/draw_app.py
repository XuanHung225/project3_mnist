import time
import tkinter as tk

import torch
from PIL import Image, ImageDraw, ImageTk

from common import MEAN, STD, load_model, preprocess_pil

CANVAS = 280      # khung vẽ 280x280 px
BRUSH = 22        # độ dày nét; nét quá mảnh là nguyên nhân sai phổ biến nhất
SCALE = 6         # phóng ảnh 28x28 lên 168x168 để dễ nhìn
BAR_W = 170


class App:
    def __init__(self, root):
        self.root = root
        root.title("Nhận diện chữ số viết tay - CNN MNIST")
        root.resizable(False, False)

        self.model = load_model()
        self.center = tk.BooleanVar(value=True)
        self.last_xy = None
        self.last_pred_time = 0.0

        left = tk.Frame(root)
        left.grid(row=0, column=0, padx=14, pady=12)
        right = tk.Frame(root)
        right.grid(row=0, column=1, padx=14, pady=12, sticky="n")

        tk.Label(left, text="Vẽ một chữ số (0-9) vào khung đen",
                 font=("Segoe UI", 11)).pack(pady=(0, 6))
        self.canvas = tk.Canvas(left, width=CANVAS, height=CANVAS, bg="black",
                                cursor="crosshair", highlightthickness=1,
                                highlightbackground="gray")
        self.canvas.pack()

        row = tk.Frame(left)
        row.pack(pady=8)
        tk.Button(row, text="Xóa (phím C)", width=12, command=self.clear).pack(side="left", padx=4)
        tk.Checkbutton(row, text="Căn giữa kiểu MNIST", variable=self.center,
                       command=self.predict).pack(side="left", padx=4)

        self.result = tk.Label(right, text="?", font=("Segoe UI", 72, "bold"), width=2)
        self.result.pack()
        self.conf = tk.Label(right, text="Độ tin cậy: -", font=("Segoe UI", 12))
        self.conf.pack()
        tk.Label(right, text="Ảnh 28x28 mà mô hình nhìn thấy",
                 font=("Segoe UI", 9)).pack(pady=(10, 2))
        self.view = tk.Label(right, bg="black")
        self.view.pack()
        self.bars = tk.Canvas(right, width=BAR_W + 90, height=200, highlightthickness=0)
        self.bars.pack(pady=(10, 0))

        self.canvas.bind("<ButtonPress-1>", self.on_down)
        self.canvas.bind("<B1-Motion>", self.on_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_up)
        root.bind("<Key-c>", lambda e: self.clear())
        root.bind("<Key-C>", lambda e: self.clear())

        self.clear()

    # ---------- vẽ ----------
    def stroke(self, x0, y0, x1, y1):
        r = BRUSH / 2
        self.canvas.create_line(x0, y0, x1, y1, fill="white", width=BRUSH,
                                capstyle=tk.ROUND, joinstyle=tk.ROUND)
        self.draw.line([x0, y0, x1, y1], fill=255, width=BRUSH)
        for x, y in ((x0, y0), (x1, y1)):
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
            self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def on_down(self, e):
        self.last_xy = (e.x, e.y)
        self.stroke(e.x, e.y, e.x, e.y)

    def on_move(self, e):
        if self.last_xy is None:
            return
        self.stroke(*self.last_xy, e.x, e.y)
        self.last_xy = (e.x, e.y)
        if time.monotonic() - self.last_pred_time > 0.15:   # dự đoán trực tiếp khi đang vẽ
            self.predict()

    def on_up(self, e):
        self.last_xy = None
        self.predict()

    def clear(self):
        self.canvas.delete("all")
        self.img = Image.new("L", (CANVAS, CANVAS), 0)      # bản sao trong bộ nhớ: chữ trắng, nền đen
        self.draw = ImageDraw.Draw(self.img)
        self.result.config(text="?")
        self.conf.config(text="Độ tin cậy: -")
        self.bars.delete("all")
        self.photo = ImageTk.PhotoImage(Image.new("L", (28 * SCALE, 28 * SCALE), 0))
        self.view.config(image=self.photo)

    # ---------- dự đoán ----------
    def predict(self):
        self.last_pred_time = time.monotonic()
        if self.img.getbbox() is None:          # khung vẽ trống
            return
        mode = "center" if self.center.get() else "basic"
        x = preprocess_pil(self.img, mode)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0]
        k = int(probs.argmax())
        self.result.config(text=str(k))
        self.conf.config(text=f"Độ tin cậy: {probs[k]:.1%}")
        self.draw_bars(probs.tolist(), k)
        self.show_input(x)

    def show_input(self, x):
        a = (x[0, 0] * STD + MEAN).clamp(0, 1).mul(255).byte().numpy()
        im = Image.fromarray(a).resize((28 * SCALE, 28 * SCALE), Image.NEAREST)
        self.photo = ImageTk.PhotoImage(im)        # giữ tham chiếu để ảnh không bị xóa
        self.view.config(image=self.photo)

    def draw_bars(self, probs, best):
        c = self.bars
        c.delete("all")
        for d, p in enumerate(probs):
            y = d * 20 + 2
            c.create_text(8, y + 8, text=str(d), anchor="w", font=("Consolas", 10, "bold"))
            c.create_rectangle(26, y + 2, 26 + BAR_W * p, y + 14,
                               fill="#2e86de" if d == best else "#b2bec3", width=0)
            c.create_text(26 + BAR_W + 6, y + 8, text=f"{p:.1%}", anchor="w", font=("Consolas", 9))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()