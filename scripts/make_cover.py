#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError as exc:
    raise SystemExit("Pillow is required to generate cover.png in this environment.") from exc


def font(size: int, bold: bool = False):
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


def main() -> int:
    out = Path("assets")
    out.mkdir(exist_ok=True)
    img = Image.new("RGB", (560, 280), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 560, 280), fill=(248, 250, 252))
    draw.rectangle((0, 0, 560, 16), fill=(37, 99, 235))
    draw.rectangle((0, 264, 560, 280), fill=(22, 163, 74))
    draw.text((34, 48), "LENA-4B", fill=(15, 23, 42), font=font(54, True))
    draw.text((36, 112), "Local Energy No-Backprop Learning", fill=(30, 41, 59), font=font(22, True))
    draw.text((36, 158), "4B mutable int8 slots", fill=(51, 65, 85), font=font(20))
    draw.text((36, 188), "zero autograd | zero optimizer | zero pretrained weights", fill=(51, 65, 85), font=font(17))
    draw.rounded_rectangle((378, 66, 512, 200), radius=12, fill=(255, 255, 255), outline=(148, 163, 184), width=2)
    draw.text((402, 95), "AUDIT", fill=(37, 99, 235), font=font(25, True))
    draw.text((397, 132), "READY", fill=(22, 163, 74), font=font(25, True))
    img.save(out / "cover.png")
    print(out / "cover.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
