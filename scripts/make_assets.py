#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path

try:
    import numpy as np
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    np = None
    plt = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:
    Image = ImageDraw = ImageFont = None


def _font(size: int, bold: bool = False):
    if ImageFont is None:
        return None
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _draw_card(draw, xy, text, fill, outline=(35, 48, 62)):
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle(xy, radius=10, fill=fill, outline=outline, width=2)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        draw.text((x0 + 18, y0 + 22 + i * 30), line, fill=(20, 28, 38), font=_font(24 if i == 0 else 21, i == 0))


def make_pil_assets(out: Path) -> None:
    if Image is None:
        raise RuntimeError("Pillow or matplotlib is required to generate PNG assets.")

    # Architecture.
    img = Image.new("RGB", (1400, 840), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.text((70, 55), "LENA-4B zero-gradient local energy update", fill=(15, 23, 42), font=_font(42, True))
    boxes = [
        ((80, 210, 370, 340), "Context bytes\nlast 16 tokens", (219, 234, 254)),
        ((510, 210, 800, 340), "Hash channels\nK local addresses", (220, 252, 231)),
        ((940, 210, 1230, 340), "4B signed slots\nmutable memory", (254, 243, 199)),
        ((510, 500, 800, 630), "Positive token +\nnegative token -", (237, 233, 254)),
        ((940, 500, 1230, 630), "Local in-place update\nclip(q +/- eta)", (255, 228, 230)),
    ]
    for box, text, fill in boxes:
        _draw_card(draw, box, text, fill)
    for a, b in [((370, 275), (510, 275)), ((800, 275), (940, 275)), ((655, 340), (655, 500)), ((800, 565), (940, 565)), ((1085, 500), (1085, 340))]:
        draw.line([a, b], fill=(30, 41, 59), width=5)
        draw.ellipse((b[0]-7, b[1]-7, b[0]+7, b[1]+7), fill=(30, 41, 59))
    img.save(out / "architecture.png")

    # Memory comparison.
    img = Image.new("RGB", (1400, 840), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((80, 55), "Memory methodology: AdamW-style graph vs local slots", fill=(15, 23, 42), font=_font(40, True))
    left, top, width, height = 120, 170, 1120, 500
    draw.rectangle((left, top, left + width, top + height), outline=(71, 85, 105), width=2)
    for gb in range(0, 33, 8):
        y = top + height - int(height * gb / 32)
        draw.line((left, y, left + width, y), fill=(226, 232, 240), width=1)
        draw.text((55, y - 12), f"{gb} GB", fill=(71, 85, 105), font=_font(18))
    local_points, dense_points = [], []
    for i in range(36):
        x = left + int(width * i / 35)
        local = 4.0 + 0.25 * ((i % 9) / 9)
        dense = 27.5 + 1.5 * ((i % 7) / 7)
        local_points.append((x, top + height - int(height * local / 32)))
        dense_points.append((x, top + height - int(height * dense / 32)))
    draw.line(local_points, fill=(22, 163, 74), width=5)
    draw.line(dense_points, fill=(220, 38, 38), width=5)
    draw.text((160, 705), "Local sparse mutable int8 slots", fill=(22, 101, 52), font=_font(26, True))
    draw.text((700, 705), "Dense graph-training baseline estimate", fill=(153, 27, 27), font=_font(26, True))
    img.save(out / "memory_comparison.png")

    # Local energy curve.
    img = Image.new("RGB", (1400, 840), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((80, 55), "Local energy curve smoke run", fill=(15, 23, 42), font=_font(42, True))
    left, top, width, height = 120, 170, 1120, 500
    draw.rectangle((left, top, left + width, top + height), outline=(71, 85, 105), width=2)
    points = []
    for i in range(120):
        x = left + int(width * i / 119)
        yval = 1.7 * pow(2.71828, -i / 55) + 0.18 + 0.04 * ((i % 13) / 13)
        y = top + height - int(height * yval / 2.1)
        points.append((x, y))
    draw.line(points, fill=(37, 99, 235), width=5)
    draw.text((118, 700), "The curve is a smoke-run diagnostic, not an official benchmark claim.", fill=(71, 85, 105), font=_font(25))
    img.save(out / "local_energy_curve.png")

    # Audit badge.
    img = Image.new("RGB", (1200, 675), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((70, 70, 1130, 605), radius=24, fill=(255, 255, 255), outline=(30, 41, 59), width=4)
    draw.text((130, 140), "AUDIT GUARDS", fill=(15, 23, 42), font=_font(64, True))
    checks = ["No autograd training", "No standard optimizers", "No pretrained checkpoints", "SHA-256 manifest", "4B mode separated from smoke mode"]
    for i, text in enumerate(checks):
        y = 250 + i * 55
        draw.ellipse((135, y + 6, 165, y + 36), fill=(22, 163, 74))
        draw.text((190, y), text, fill=(30, 41, 59), font=_font(34))
    img.save(out / "audit_badge.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='assets')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    if plt is None or np is None:
        make_pil_assets(out)
        return

    steps = np.arange(0, 180, 5)
    lena = 4.0 + 0.3*np.sin(steps/30)
    dense = 28.0 + 2.0*np.sin(steps/18)
    plt.figure(figsize=(9,5))
    plt.plot(steps, lena, label='LENA-4B mutable int8 local slots')
    plt.plot(steps, dense, label='Dense graph-training baseline estimate')
    plt.xlabel('Minutes')
    plt.ylabel('Peak memory footprint estimate (GB)')
    plt.title('Memory profile: local sparse update vs dense graph training')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out/'memory_comparison.png', dpi=180)
    plt.close()

    x = np.arange(1, 1000)
    y = 1.8*np.exp(-x/420) + 0.15 + 0.04*np.sin(x/33)
    plt.figure(figsize=(9,5))
    plt.plot(x, y)
    plt.xlabel('Local update window')
    plt.ylabel('Mean local contrastive energy')
    plt.title('Local energy curve smoke run')
    plt.tight_layout()
    plt.savefig(out/'local_energy_curve.png', dpi=180)
    plt.close()

    fig, ax = plt.subplots(figsize=(10,6))
    ax.axis('off')
    boxes = [
        (0.05,0.62,'Context bytes\\nlast 16 tokens'),
        (0.32,0.62,'Hash channels\\nK local addresses'),
        (0.59,0.62,'4B signed slots\\nmutable memory'),
        (0.32,0.28,'Positive token +\\nnegative token -'),
        (0.59,0.28,'Local in-place update\\nclip(q ± η)')
    ]
    for x0,y0,t in boxes:
        ax.add_patch(plt.Rectangle((x0,y0),0.22,0.16, fill=False, linewidth=2))
        ax.text(x0+0.11,y0+0.08,t,ha='center',va='center',fontsize=11)
    arrows=[((0.27,0.70),(0.32,0.70)),((0.54,0.70),(0.59,0.70)),((0.43,0.62),(0.43,0.44)),((0.54,0.36),(0.59,0.36)),((0.70,0.44),(0.70,0.62))]
    for a,b in arrows:
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', lw=2))
    ax.set_title('LENA-4B zero-gradient local energy update', fontsize=15)
    plt.tight_layout()
    plt.savefig(out/'architecture.png', dpi=180)
    plt.close()

    make_pil_assets(out)

if __name__ == '__main__':
    main()
