#!/usr/bin/env python3
"""Compara la matriz TAE: PSNR entre steps y nitidez (varianza del laplaciano).
Uso: python3 tae_compare.py
"""
import glob
import math
import os
import sys

from PIL import Image, ImageFilter

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    return Image.open(path).convert("RGB")


def psnr(a, b):
    if a.size != b.size:
        return float("nan")
    pa, pb = a.tobytes(), b.tobytes()
    se = sum((x - y) * (x - y) for x, y in zip(pa, pb))
    mse = se / len(pa)
    if mse == 0:
        return float("inf")
    return 10 * math.log10(255.0 * 255.0 / mse)


def sharp(img):
    g = img.convert("L").filter(ImageFilter.Kernel((3, 3),
        [0, -1, 0, -1, 4, -1, 0, -1, 0], 1, 128))
    h = g.histogram()
    n = sum(h)
    mean = sum(i * c for i, c in enumerate(h)) / n
    var = sum(c * (i - mean) ** 2 for i, c in enumerate(h)) / n
    return var


def group(prefix):
    out = {}
    for p in sorted(glob.glob(os.path.join(MODELS, f"{prefix}_s*.png"))):
        steps = int(p.rsplit("_s", 1)[1].split(".")[0])
        out[steps] = p
    return out


def show_group(title, prefix):
    files = group(prefix)
    if not files:
        return None
    print(f"\n=== {title} ===")
    print(f"{'steps':>6} {'px':>10} {'nitidez':>10} {'PSNR vs s1':>12}")
    imgs = {s: load(p) for s, p in files.items()}
    ref = imgs[min(imgs)]
    for s in sorted(imgs):
        img = imgs[s]
        print(f"{s:>6} {img.size[0]}x{img.size[1]:>4} {sharp(img):>10.1f} "
              f"{psnr(img, ref):>12.2f}")
    return imgs


tae256 = show_group("vibrant + taesdxl 256²", "tae_r256")
tae512 = show_group("vibrant + taesdxl 512²", "tae_r512")
sdxs256 = show_group("SDXS 256² (TAE integrado)", "sdxs_r256")
sdxs512 = show_group("SDXS 512² (TAE integrado)", "sdxs_r512")

# control VAE completo vs TAE a 512²/4steps
fv = os.path.join(MODELS, "fullvae_r512_s4.png")
if os.path.exists(fv) and tae512 and 4 in tae512:
    a, b = load(fv), tae512[4]
    print("\n=== 512² 4 steps: VAE completo vs taesdxl ===")
    print(f"  fullvae  nitidez {sharp(a):.1f} | tae nitidez {sharp(b):.1f}")
    print(f"  PSNR(fullvae, tae) = {psnr(a, b):.2f} dB")
