"""Distribution plot for the 84 distinct MNLI transitions. Requires Pillow."""
import csv
from pathlib import Path
from statistics import median
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parent / "results"
with (out / "p1_examples.csv").open() as f:
    rows = list(csv.DictReader(f))

W, H, S = 1140, 565, 3
img = Image.new("RGB", (W*S, H*S), "#ffffff")
draw = ImageDraw.Draw(img)
ink, gray = "#122f44", "#476075"
teal, orange = "#047767", "#bd4927"
font = Path("/System/Library/Fonts")
cjk = font / "STHeiti Medium.ttc"
latin = font / "Supplemental" / "Arial.ttf"
bold = font / "Supplemental" / "Arial Bold.ttf"


def text(x, y, s, size, color=ink, anchor="lm", weight=False):
    path = cjk if not s.isascii() else (bold if weight else latin)
    draw.text((x*S, y*S), s, font=ImageFont.truetype(str(path), size*S), fill=color, anchor=anchor)


def line(x, y, u, v, color, width=1):
    draw.line((x*S, y*S, u*S, v*S), fill=color, width=width*S)


def box(x, y, u, v, color):
    draw.rectangle((x*S, y*S, u*S, v*S), fill=color)


text(30, 34, "哪些 MNLI 答案会被双层段干预改变？", 26)
text(30, 71, "O1    /    Seed 43    /    P1   (L1 + L2)    /    84 MNLI transitions after learning QQP", 16, gray)
line(30, 97, 1110, 97, "#cddbe2")
groups = [("restored", "修复", "Restored", teal), ("still_lost", "仍然遗忘", "Still lost", gray),
          ("reversed", "收益回退", "Reversed", orange), ("retained_gain", "收益保留", "Retained", gray)]
for i, (key, label, en, color) in enumerate(groups):
    y = 193 + 71*i
    text(31, y-9, label, 18, color)
    text(31, y+13, en, 14, color)
    text(167, y, "n = " + str(sum(r["group"] == key for r in rows)), 15, gray, "rm")
line(30, 299, 1110, 299, "#dbe6ec")
for idx, (metric, zh, en, low, high, ticks) in enumerate([
        ("confidence", "干预前置信度", "Top probability", 0.3, 1.0, [.3,.4,.5,.6,.7,.8,.9,1]),
        ("distance", "干预前边界距离", "Logit distance", 0, 4, [0,.5,1,1.5,2,2.5,3,3.5,4])]):
    start, width = 201+472*idx, 349
    text(start, 127, zh, 19)
    text(start+165, 128, en, 15, gray)
    text(start+433, 128, "中位数", 15, gray, "rm")
    def X(val):
        return start + (val-low)*width/(high-low)
    def display(val):
        return f"{val:.1%}" if not idx else f"{val:.3f}"
    for t in ticks:
        line(X(t), 157, X(t), 438, "#e1e9ed")
        text(X(t), 459, f"{t:.0%}" if not idx else f"{t:g}", 13, gray, "mm")
    for i, (key, _, _, color) in enumerate(groups):
        y = 193+71*i
        vals = sorted(float(r["full_"+metric]) for r in rows if r["group"] == key)
        assert min(vals) >= low and max(vals) <= high, (key, metric, min(vals), max(vals))
        mid = median(vals)
        positions = []
        for val in vals:
            x = X(val)
            dy = next(h for h in [0,-9,9,-18,18,-27,27] if all(
                (x-a)**2 + (h-b)**2 >= 77 for a,b in positions))
            positions.append((x, dy))
            draw.ellipse(((x-3.9)*S,(y+dy-3.9)*S,(x+3.9)*S,(y+dy+3.9)*S),fill=color)
        line(X(mid), y-20, X(mid), y+20, ink, 2)
        text(start+433, y, display(mid), 17, color, "rm", True)
line(30, 485, 1110, 485, "#cddbe2")
text(30, 510, "每个点代表一道题，竖线表示中位数。距离越小，模型越容易改变预测类别。", 16, ink)
text(30, 539, "Each dot is one example. Bars mark medians. Distance is measured in logit space before intervention.", 15, gray)
img.resize((W*2,H*2), Image.Resampling.LANCZOS).save(out/"p1_distributions.png")
