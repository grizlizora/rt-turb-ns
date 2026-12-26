"""Generate real-data GitHub-dark animated hero GIF for RT-TURB-NS.

Runs the actual compiled Rust `rt_turb_ns._core.RtTurbSolver` on the 3D Taylor-Green Vortex
(Re=1600, 32^3, t in [0, 12]) for the left panel and plots verified live NVIDIA L4 speedup
ratios against the same-GPU Fourier cuFFT RK4 baseline on the right panel.
"""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from rt_turb_ns import _core

ROOT = Path(__file__).resolve().parent.parent
OUT_GIF = ROOT / "docs" / "assets" / "rt-turb-ns-tgv.gif"

BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
FG = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
TEAL = "#39d353"
PURPLE = "#bc8cff"
ORANGE = "#f0883e"


def _collect_tgv_frames(n: int = 32, re: float = 1600.0, dt: float = 0.05, n_frames: int = 32, steps_per_frame: int = 8) -> list[dict[str, object]]:
    """Advance real 3D TGV in Rust and capture mid-plane vorticity magnitude |omega| slices."""
    solver = _core.RtTurbSolver(n, n, n, re, 42)
    vol = math.tau**3
    z_idx = n // 4  # z = pi/2 plane where TGV vortex stretching peaks
    frames: list[dict[str, object]] = []
    t_now = 0.0
    for f_idx in range(n_frames):
        if f_idx == 0:
            rep = dict(solver.step_macro(dt))
            t_now += dt
        else:
            rep = {}
            for _ in range(steps_per_frame):
                rep = dict(solver.step_macro(dt))
                t_now += dt
        w_flat = np.asarray(solver.vorticity_field(), dtype=np.float64).reshape(3, n, n, n)
        w_mag = np.sqrt(w_flat[0, :, :, z_idx] ** 2 + w_flat[1, :, :, z_idx] ** 2 + w_flat[2, :, :, z_idx] ** 2)
        frames.append({
            "t": t_now,
            "ek": float(rep["energy"]) / vol,
            "div_inf": float(rep["div_inf"]),
            "w_mag": w_mag,
        })
    return frames


def _render_frame(frame: dict[str, object], vmax: float, dpi: int = 115) -> Image.Image:
    fig = plt.figure(figsize=(11.0, 5.15), dpi=dpi, facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.97, top=0.79, bottom=0.175, wspace=0.44)

    # Top title (no hardcoded repo version)
    fig.text(
        0.5, 0.942,
        "RT-TURB-NS  ·  Real-Time Structure-Preserving 3D Navier-Stokes",
        ha="center", va="center", color=FG, fontsize=13.8, fontweight="bold", family="DejaVu Sans",
    )
    fig.text(
        0.5, 0.892,
        "Live Rust 32³ Taylor-Green Vortex (Re = 1600)  &  Verified NVIDIA L4 vs Same-GPU cuFFT RK4",
        ha="center", va="center", color=MUTED, fontsize=9.3, family="DejaVu Sans",
    )

    # Left Panel: Real 3D TGV Vorticity |omega|
    ax1 = fig.add_subplot(1, 2, 1, facecolor=PANEL)
    w_mag = np.asarray(frame["w_mag"], dtype=np.float64)
    im = ax1.imshow(w_mag.T, origin="lower", cmap="inferno", vmin=0.0, vmax=vmax, extent=[0, 2 * math.pi, 0, 2 * math.pi], interpolation="bicubic")
    ax1.set_title(
        f"3D TGV |ω| (z = π/2)   t = {float(frame['t']):5.2f}   Eₖ = {float(frame['ek']):.4f}",
        color=FG, fontsize=9.8, fontweight="bold", pad=8,
    )
    ax1.set_xlabel("x  (periodic [0, 2π])", color=MUTED, fontsize=8.5, labelpad=4)
    ax1.set_ylabel("y", color=MUTED, fontsize=8.5, labelpad=4)
    ax1.set_xticks([0, math.pi, 2 * math.pi])
    ax1.set_xticklabels(["0", "π", "2π"], color=MUTED, fontsize=8)
    ax1.set_yticks([0, math.pi, 2 * math.pi])
    ax1.set_yticklabels(["0", "π", "2π"], color=MUTED, fontsize=8)
    for sp in ax1.spines.values():
        sp.set_edgecolor(BORDER)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
    cbar.ax.tick_params(colors=MUTED, labelsize=7.5)
    cbar.outline.set_edgecolor(BORDER)
    # Live divergence readout badge inside top-left of panel
    div_val = float(frame["div_inf"])
    ax1.text(
        0.03, 0.96, f"‖∇·u‖∞ = {div_val:.2e}",
        transform=ax1.transAxes, ha="left", va="top", color=TEAL, fontsize=8.2,
        family="DejaVu Sans Mono", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": BG, "edgecolor": BORDER, "alpha": 0.88},
    )

    # Right Panel: Verified NVIDIA L4 Speedup vs Same-GPU Fourier cuFFT RK4
    ax2 = fig.add_subplot(1, 2, 2, facecolor=PANEL)
    labels = [
        "64³ FP32\n(1441 vs 284 FPS)",
        "128³ Mixed vs FP64\n(76.5 vs 15.6 FPS)",
        "64³ Mixed vs FP64\n(943 vs 265 FPS)",
        "128³ FP32\n(103 vs 64.4 FPS)",
        "128³ Mixed vs FP32\n(76.5 vs 64.4 FPS)",
    ]
    speedups = [5.08, 4.90, 3.56, 1.60, 1.19]
    colors = [CYAN, TEAL, PURPLE, ORANGE, "#79c0ff"]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, speedups, height=0.56, color=colors, edgecolor="#0d1117", linewidth=0.8)
    ax2.axvline(1.0, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, color=FG, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 6.25)
    ax2.set_xlabel("Speedup vs Same-GPU Fourier cuFFT RK4 (×)", color=MUTED, fontsize=8.5, labelpad=4)
    ax2.set_title("Verified NVIDIA L4 Speedup (1:1 Same GPU)", color=FG, fontsize=9.8, fontweight="bold", pad=8)
    ax2.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax2.grid(axis="x", color=BORDER, linestyle=":", linewidth=0.7, alpha=0.7)
    ax2.set_axisbelow(True)
    for sp in ax2.spines.values():
        sp.set_edgecolor(BORDER)
    for bar, val in zip(bars, speedups, strict=True):
        ax2.text(
            val + 0.12, bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}×", va="center", ha="left", color=FG, fontsize=8.6, fontweight="bold",
        )

    # Bottom footer pill
    pill = FancyBboxPatch(
        (0.04, 0.025), 0.92, 0.062,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        transform=fig.transFigure, facecolor=PANEL, edgecolor=BORDER, linewidth=1.0,
    )
    fig.patches.append(pill)
    fig.text(
        0.5, 0.056,
        "Symanzik O(h⁴) DEC + Lamb-Cayley  ·  L4 Mixed 128³: 76.5 FPS (div 4.3e-19)  ·  CBC-1971 32³: 0.154 vs Smag 0.190  ·  MIT",
        ha="center", va="center", color=FG, fontsize=8.4, family="DejaVu Sans",
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE, colors=128)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate real-data GitHub-dark hero GIF.")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional dir for frame 0 & last PNGs.")
    args = parser.parse_args()
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    frames_data = _collect_tgv_frames(n=32, re=1600.0, dt=0.05, n_frames=30, steps_per_frame=8)
    vmax = max(float(np.percentile(np.asarray(f["w_mag"]), 96.5)) for f in frames_data)
    imgs = [_render_frame(f, vmax=vmax) for f in frames_data]
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        imgs[0].convert("RGB").save(args.preview_dir / "hero_frame_first.png")
        imgs[-1].convert("RGB").save(args.preview_dir / "hero_frame_last.png")
    # Save optimized GIF
    imgs[0].save(
        OUT_GIF,
        save_all=True,
        append_images=imgs[1:],
        duration=110,
        loop=0,
        optimize=True,
    )
    size_kb = OUT_GIF.stat().st_size / 1024.0
    print(f"Generated {OUT_GIF} ({len(imgs)} frames, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
