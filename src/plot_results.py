"""
Publication-Quality Figure Generator using Pure Pillow (PIL) + NumPy.

Because bundled Python ships with Pillow + NumPy (without matplotlib), this module
renders crisp 2x supersampled anti-aliased scientific charts (line plots, grouped bar
charts, multi-panel figures) directly to PNG with clean typography, legends, grids,
and colorblind-friendly academic palettes.

Generates 5 figures in figures/:
  1. fig1_semantic_fidelity_and_convergence.png
  2. fig2_varying_users_performance.png
  3. fig3_varying_bandwidth_performance.png
  4. fig4_rain_attenuation_robustness.png
  5. fig5_default_scenario_comparison.png
"""

import json
import os
import math
from typing import List, Tuple, Dict
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Academic colorblind-safe palette (Okabe-Ito inspired)
PALETTE = {
    "Local-Only": (127, 127, 127),          # Slate gray
    "Bit-SEC (Equal)": (213, 94, 0),        # Vermilion
    "Bit-SEC (Opt)": (230, 159, 0),         # Orange-amber
    "SemCom-SEC (Fixed)": (0, 158, 115),    # Bluish green
    "SA-JORA (Proposed)": (0, 114, 178),    # Deep academic blue
}

MARKERS = {
    "Local-Only": "square",
    "Bit-SEC (Equal)": "triangle",
    "Bit-SEC (Opt)": "diamond",
    "SemCom-SEC (Fixed)": "circle_open",
    "SA-JORA (Proposed)": "circle_solid",
}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load a crisp TrueType font available on Windows, fallback to default."""
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_marker(draw: ImageDraw.ImageDraw, x: float, y: float, kind: str, color: Tuple[int, int, int], r: int = 8):
    if kind == "circle_solid":
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(255, 255, 255), width=2)
    elif kind == "circle_open":
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255), outline=color, width=3)
    elif kind == "square":
        draw.rectangle((x - r, y - r, x + r, y + r), fill=color, outline=(255, 255, 255), width=2)
    elif kind == "diamond":
        pts = [(x, y - r - 2), (x + r + 2, y), (x, y + r + 2), (x - r - 2, y)]
        draw.polygon(pts, fill=color, outline=(255, 255, 255))
    elif kind == "triangle":
        pts = [(x, y - r - 2), (x + r + 1, y + r), (x - r - 1, y + r)]
        draw.polygon(pts, fill=color, outline=(255, 255, 255))


def draw_dashed_line(draw: ImageDraw.ImageDraw, p1, p2, color, width=2, dash=10, gap=8):
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1e-6:
        return
    dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line((x1 + dx * pos, y1 + dy * pos, x1 + dx * end, y1 + dy * end), fill=color, width=width)
        pos += dash + gap


def nice_bounds(ymin: float, ymax: float, force_zero: bool = False) -> Tuple[float, float, List[float]]:
    if force_zero:
        ymin = min(0.0, ymin)
    span = max(ymax - ymin, 1e-6)
    pad = 0.12 * span
    lo = 0.0 if (force_zero and ymin >= 0) else (ymin - 0.05 * span)
    hi = ymax + pad
    raw_step = (hi - lo) / 5.0
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.2:
        step = 1.0 * mag
    elif norm <= 2.5:
        step = 2.0 * mag
    elif norm <= 5.5:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    lo_nice = math.floor(lo / step) * step
    hi_nice = math.ceil(hi / step) * step
    ticks = []
    v = lo_nice
    while v <= hi_nice + 1e-9:
        ticks.append(round(v, 6))
        v += step
    return lo_nice, hi_nice, ticks


def draw_line_panel(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    xlabel: str,
    ylabel: str,
    x_vals: List[float],
    series: Dict[str, List[float]],
    colors: Dict[str, Tuple[int, int, int]],
    markers: Dict[str, str],
    force_zero: bool = False,
    ylim: Tuple[float, float] = None,
    x_labels: List[str] = None,
    show_legend: bool = True,
    legend_loc: str = "top_left",
    hline: Tuple[float, str] = None,
):
    """Draw a clean academic line plot inside `box = (x0, y0, x1, y1)` (2x supersampled)."""
    x0, y0, x1, y1 = box
    font_title = load_font(30, bold=True)
    font_axis = load_font(24, bold=True)
    font_tick = load_font(20, bold=False)
    font_leg = load_font(20, bold=False)

    # Inner plot area
    px0, py0 = x0 + 115, y0 + 62
    px1, py1 = x1 - 35, y1 - 85

    all_y = [v for vals in series.values() for v in vals]
    if ylim is not None:
        ymin, ymax = ylim
        step = (ymax - ymin) / 5.0
        yticks = [round(ymin + i * step, 4) for i in range(6)]
    else:
        ymin, ymax, yticks = nice_bounds(min(all_y), max(all_y), force_zero=force_zero)

    xmin, xmax = min(x_vals), max(x_vals)
    if xmax == xmin:
        xmax = xmin + 1.0

    def tx(x):
        return px0 + (x - xmin) / (xmax - xmin) * (px1 - px0)

    def ty(y):
        return py1 - (y - ymin) / (ymax - ymin) * (py1 - py0)

    # Background & border
    draw.rectangle((px0, py0, px1, py1), fill=(252, 253, 255), outline=(60, 60, 60), width=2)

    # Horizontal grid + Y ticks
    for yv in yticks:
        yy = ty(yv)
        if py0 <= yy <= py1 + 1:
            draw.line((px0, yy, px1, yy), fill=(225, 229, 235), width=2)
            draw.line((px0 - 7, yy, px0, yy), fill=(60, 60, 60), width=2)
            lbl = f"{yv:.2f}" if abs(ymax - ymin) < 2.5 else (f"{yv:.1f}" if abs(ymax - ymin) < 15 else f"{yv:.0f}")
            bbox = draw.textbbox((0, 0), lbl, font=font_tick)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((px0 - 14 - tw, yy - th / 2 - 2), lbl, fill=(40, 40, 40), font=font_tick)

    # Vertical grid + X ticks
    step_idx = max(1, len(x_vals) // 6)
    tick_indices = list(range(0, len(x_vals), step_idx))
    if (len(x_vals) - 1) not in tick_indices:
        tick_indices.append(len(x_vals) - 1)
    for idx in tick_indices:
        xv = x_vals[idx]
        xx = tx(xv)
        draw.line((xx, py0, xx, py1), fill=(235, 238, 242), width=1)
        draw.line((xx, py1, xx, py1 + 7), fill=(60, 60, 60), width=2)
        lbl = x_labels[idx] if x_labels else (f"{xv:.0f}" if abs(xv - round(xv)) < 1e-4 else f"{xv:.1f}")
        bbox = draw.textbbox((0, 0), lbl, font=font_tick)
        tw = bbox[2] - bbox[0]
        draw.text((xx - tw / 2, py1 + 12), lbl, fill=(40, 40, 40), font=font_tick)

    # Optional horizontal reference line
    if hline is not None:
        hv, hlabel = hline
        hy = ty(hv)
        if py0 <= hy <= py1:
            draw_dashed_line(draw, (px0, hy), (px1, hy), color=(180, 40, 40), width=3, dash=12, gap=8)
            draw.text((px1 - 190, hy - 28), hlabel, fill=(180, 40, 40), font=font_tick)

    # Plot curves
    for name, vals in series.items():
        col = colors.get(name, (40, 40, 40))
        pts = [(tx(x), ty(y)) for x, y in zip(x_vals, vals)]
        lw = 5 if "Proposed" in name else 4
        for i in range(len(pts) - 1):
            draw.line((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]), fill=col, width=lw)
        # Draw markers (skip dense points if >15)
        m_step = 1 if len(pts) <= 15 else max(1, len(pts) // 8)
        mk = markers.get(name, "circle_solid")
        for i in range(0, len(pts), m_step):
            draw_marker(draw, pts[i][0], pts[i][1], mk, col, r=8 if "Proposed" in name else 7)

    # Title & axis labels
    tb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((px0 + px1) / 2 - (tb[2] - tb[0]) / 2, y0 + 12), title, fill=(20, 25, 35), font=font_title)

    xb = draw.textbbox((0, 0), xlabel, font=font_axis)
    draw.text(((px0 + px1) / 2 - (xb[2] - xb[0]) / 2, py1 + 44), xlabel, fill=(30, 30, 30), font=font_axis)

    # Rotated Y label via temporary image
    yb = draw.textbbox((0, 0), ylabel, font=font_axis)
    yw, yh = yb[2] - yb[0] + 10, yb[3] - yb[1] + 10
    y_img = Image.new("RGBA", (yw, yh), (255, 255, 255, 0))
    ImageDraw.Draw(y_img).text((4, 2), ylabel, fill=(30, 30, 30, 255), font=font_axis)
    y_rot = y_img.rotate(90, expand=True)
    # Paste onto underlying image via draw._image
    draw._image.paste(y_rot, (x0 + 14, int((py0 + py1) / 2 - y_rot.height / 2)), y_rot)

    # Legend
    if show_legend:
        items = list(series.keys())
        max_tw = max(draw.textbbox((0, 0), it, font=font_leg)[2] for it in items)
        leg_w = max_tw + 66
        leg_h = len(items) * 30 + 18
        if legend_loc == "top_left":
            lx0, ly0 = px0 + 14, py0 + 14
        elif legend_loc == "top_right":
            lx0, ly0 = px1 - leg_w - 14, py0 + 14
        elif legend_loc == "bottom_right":
            lx0, ly0 = px1 - leg_w - 14, py1 - leg_h - 14
        else:
            lx0, ly0 = px0 + 14, py1 - leg_h - 14

        draw.rectangle((lx0, ly0, lx0 + leg_w, ly0 + leg_h), fill=(255, 255, 255), outline=(180, 185, 195), width=2)
        for idx, name in enumerate(items):
            col = colors.get(name, (40, 40, 40))
            cy = ly0 + 22 + idx * 30
            draw.line((lx0 + 12, cy, lx0 + 46, cy), fill=col, width=4)
            draw_marker(draw, lx0 + 29, cy, markers.get(name, "circle_solid"), col, r=6)
            draw.text((lx0 + 54, cy - 12), name, fill=(30, 30, 30), font=font_leg)


def draw_bar_panel(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    ylabel: str,
    categories: List[str],
    values: List[float],
    colors: List[Tuple[int, int, int]],
    fmt: str = "{:.2f}",
):
    x0, y0, x1, y1 = box
    font_title = load_font(30, bold=True)
    font_axis = load_font(24, bold=True)
    font_tick = load_font(19, bold=False)
    font_val = load_font(20, bold=True)

    px0, py0 = x0 + 110, y0 + 62
    px1, py1 = x1 - 30, y1 - 95

    ymin, ymax, yticks = nice_bounds(0.0, max(values) * 1.08, force_zero=True)
    draw.rectangle((px0, py0, px1, py1), fill=(252, 253, 255), outline=(60, 60, 60), width=2)

    def ty(y):
        return py1 - (y - ymin) / (ymax - ymin) * (py1 - py0)

    for yv in yticks:
        yy = ty(yv)
        if py0 <= yy <= py1 + 1:
            draw.line((px0, yy, px1, yy), fill=(225, 229, 235), width=2)
            lbl = f"{yv:.2f}" if ymax < 2.5 else (f"{yv:.1f}" if ymax < 15 else f"{yv:.0f}")
            bbox = draw.textbbox((0, 0), lbl, font=font_tick)
            draw.text((px0 - 12 - (bbox[2] - bbox[0]), yy - 10), lbl, fill=(40, 40, 40), font=font_tick)

    n = len(categories)
    slot_w = (px1 - px0) / n
    bar_w = slot_w * 0.56
    for i, (cat, val, col) in enumerate(zip(categories, values, colors)):
        cx = px0 + (i + 0.5) * slot_w
        bx0 = cx - bar_w / 2
        bx1 = cx + bar_w / 2
        by0 = ty(val)
        draw.rectangle((bx0, by0, bx1, py1), fill=col, outline=(40, 40, 40), width=2)
        val_clean = 0.0 if abs(val) < 1e-6 else val
        vtxt = fmt.format(val_clean)
        vb = draw.textbbox((0, 0), vtxt, font=font_val)
        draw.text((cx - (vb[2] - vb[0]) / 2, by0 - 28), vtxt, fill=(25, 25, 25), font=font_val)

        # Two-line category label if contains space
        parts = cat.split(" ")
        for li, part in enumerate(parts[:2]):
            pb = draw.textbbox((0, 0), part, font=font_tick)
            draw.text((cx - (pb[2] - pb[0]) / 2, py1 + 10 + li * 24), part, fill=(35, 35, 35), font=font_tick)

    tb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((px0 + px1) / 2 - (tb[2] - tb[0]) / 2, y0 + 12), title, fill=(20, 25, 35), font=font_title)

    yb = draw.textbbox((0, 0), ylabel, font=font_axis)
    y_img = Image.new("RGBA", (yb[2] - yb[0] + 10, yb[3] - yb[1] + 10), (255, 255, 255, 0))
    ImageDraw.Draw(y_img).text((4, 2), ylabel, fill=(30, 30, 30, 255), font=font_axis)
    y_rot = y_img.rotate(90, expand=True)
    draw._image.paste(y_rot, (x0 + 14, int((py0 + py1) / 2 - y_rot.height / 2)), y_rot)


def save_downsampled(img: Image.Image, path: str, scale: float = 0.5):
    w, h = int(img.width * scale), int(img.height * scale)
    img.resize((w, h), Image.Resampling.LANCZOS).save(path, format="PNG")


def generate_all_figures(results_json: str, fig_dir: str):
    os.makedirs(fig_dir, exist_ok=True)
    with open(results_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    algos = [
        "Local-Only",
        "Bit-SEC (Equal)",
        "Bit-SEC (Opt)",
        "SemCom-SEC (Fixed)",
        "SA-JORA (Proposed)",
    ]

    # -------------------------------------------------------------
    # Fig 1: Semantic Fidelity vs SNR & SA-JORA Convergence
    # -------------------------------------------------------------
    W, H = 2400, 960
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    fid_colors = {
        "rho=0.10": (230, 159, 0),
        "rho=0.18": (0, 158, 115),
        "rho=0.25": (0, 114, 178),
        "rho=0.40": (128, 70, 165),
        "Bit-Level": (213, 94, 0),
    }
    fid_markers = {
        "rho=0.10": "triangle",
        "rho=0.18": "diamond",
        "rho=0.25": "circle_solid",
        "rho=0.40": "square",
        "Bit-Level": "circle_open",
    }
    draw_line_panel(
        draw, (20, 20, 1190, 940),
        title="(a) Semantic Fidelity vs. Channel SNR",
        xlabel="Received SNR (dB)",
        ylabel="Semantic Fidelity / Task Accuracy",
        x_vals=data["fidelity_curves"]["snr_db"],
        series=data["fidelity_curves"]["curves"],
        colors=fid_colors,
        markers=fid_markers,
        ylim=(0.0, 1.05),
        legend_loc="bottom_right",
        hline=(0.85, "Min Fidelity (0.85)"),
    )

    conv_colors = {
        "K=9": (0, 158, 115),
        "K=12": (0, 114, 178),
        "K=18": (213, 94, 0),
    }
    conv_markers = {"K=9": "circle_open", "K=12": "circle_solid", "K=18": "square"}
    iters = list(range(len(next(iter(data["exp1_convergence"].values())))))
    draw_line_panel(
        draw, (1210, 20, 2380, 940),
        title="(b) Convergence of Proposed SA-JORA",
        xlabel="Alternating Optimization Iteration",
        ylabel="Average System Weighted Cost",
        x_vals=iters,
        series=data["exp1_convergence"],
        colors=conv_colors,
        markers=conv_markers,
        force_zero=False,
        legend_loc="top_right",
    )
    save_downsampled(img, os.path.join(fig_dir, "fig1_semantic_fidelity_and_convergence.png"))

    # -------------------------------------------------------------
    # Fig 2: Varying Number of Ground Users K (2x2 grid)
    # -------------------------------------------------------------
    W, H = 2400, 1720
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    ks = [int(k) for k in data["exp2_users"].keys()]

    def extract_series(exp_dict, metric, scale=1.0):
        return {
            a: [exp_dict[str(k)][a][metric] * scale for k in exp_dict.keys()]
            for a in algos
        }

    draw_line_panel(
        draw, (20, 20, 1190, 850),
        title="(a) Average Task Delay vs. Users K",
        xlabel="Number of Ground Users (K)",
        ylabel="Average Task Delay (s)",
        x_vals=ks,
        series=extract_series(data["exp2_users"], "avg_delay_s"),
        colors=PALETTE, markers=MARKERS, force_zero=True, legend_loc="top_left",
    )
    draw_line_panel(
        draw, (1210, 20, 2380, 850),
        title="(b) Average Energy Consumption vs. Users K",
        xlabel="Number of Ground Users (K)",
        ylabel="Average Energy Consumption (J)",
        x_vals=ks,
        series=extract_series(data["exp2_users"], "avg_energy_j"),
        colors=PALETTE, markers=MARKERS, force_zero=True, show_legend=False,
    )
    draw_line_panel(
        draw, (20, 870, 1190, 1700),
        title="(c) Total Uplink Bandwidth Usage vs. Users K",
        xlabel="Number of Ground Users (K)",
        ylabel="Total Allocated Bandwidth (MHz)",
        x_vals=ks,
        series=extract_series(data["exp2_users"], "total_bw_mhz"),
        colors=PALETTE, markers=MARKERS, force_zero=True, show_legend=False,
    )
    draw_line_panel(
        draw, (1210, 870, 2380, 1700),
        title="(d) Task Completion Success Rate vs. Users K",
        xlabel="Number of Ground Users (K)",
        ylabel="QoS & Fidelity Success Rate (%)",
        x_vals=ks,
        series=extract_series(data["exp2_users"], "success_rate", scale=100.0),
        colors=PALETTE, markers=MARKERS, ylim=(0.0, 108.0), show_legend=False,
    )
    save_downsampled(img, os.path.join(fig_dir, "fig2_varying_users_performance.png"))

    # -------------------------------------------------------------
    # Fig 3: Varying Satellite Bandwidth B (1x3 grid)
    # -------------------------------------------------------------
    W, H = 2640, 860
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    bws = [float(b) for b in data["exp3_bandwidth"].keys()]

    draw_line_panel(
        draw, (20, 20, 880, 840),
        title="(a) Weighted Cost vs. Bandwidth",
        xlabel="Per-Satellite Bandwidth (MHz)",
        ylabel="Average Weighted Cost",
        x_vals=bws,
        series=extract_series(data["exp3_bandwidth"], "avg_cost"),
        colors=PALETTE, markers=MARKERS, force_zero=True, legend_loc="top_right",
    )
    draw_line_panel(
        draw, (900, 20, 1760, 840),
        title="(b) Average Delay vs. Bandwidth",
        xlabel="Per-Satellite Bandwidth (MHz)",
        ylabel="Average Task Delay (s)",
        x_vals=bws,
        series=extract_series(data["exp3_bandwidth"], "avg_delay_s"),
        colors=PALETTE, markers=MARKERS, force_zero=True, show_legend=False,
    )
    draw_line_panel(
        draw, (1780, 20, 2620, 840),
        title="(c) Success Rate vs. Bandwidth",
        xlabel="Per-Satellite Bandwidth (MHz)",
        ylabel="Success Rate (%)",
        x_vals=bws,
        series=extract_series(data["exp3_bandwidth"], "success_rate", scale=100.0),
        colors=PALETTE, markers=MARKERS, ylim=(0.0, 108.0), show_legend=False,
    )
    save_downsampled(img, os.path.join(fig_dir, "fig3_varying_bandwidth_performance.png"))

    # -------------------------------------------------------------
    # Fig 4: Rain Attenuation / Channel Harshness Robustness
    # -------------------------------------------------------------
    W, H = 2400, 920
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    rains = [float(r) for r in data["exp4_rain"].keys()]

    draw_line_panel(
        draw, (20, 20, 1190, 900),
        title="(a) System Weighted Cost under Rain Fade",
        xlabel="Rain Attenuation Multiplier (x)",
        ylabel="Average System Weighted Cost",
        x_vals=rains,
        series=extract_series(data["exp4_rain"], "avg_cost"),
        colors=PALETTE, markers=MARKERS, force_zero=True, legend_loc="top_left",
    )
    draw_line_panel(
        draw, (1210, 20, 2380, 900),
        title="(b) QoS & Fidelity Success Rate under Rain Fade",
        xlabel="Rain Attenuation Multiplier (x)",
        ylabel="Success Rate (%)",
        x_vals=rains,
        series=extract_series(data["exp4_rain"], "success_rate", scale=100.0),
        colors=PALETTE, markers=MARKERS, ylim=(0.0, 108.0), show_legend=False,
    )
    save_downsampled(img, os.path.join(fig_dir, "fig4_rain_attenuation_robustness.png"))

    # -------------------------------------------------------------
    # Fig 5: Default Scenario (K=12, B=20 MHz) Bar Comparison
    # -------------------------------------------------------------
    W, H = 2400, 920
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    d12 = data["exp2_users"]["12"]
    short_names = ["Local Only", "Bit-SEC Equal", "Bit-SEC Opt", "SemCom Fixed", "SA-JORA Proposed"]
    bar_cols = [PALETTE[a] for a in algos]

    draw_bar_panel(
        draw, (20, 20, 800, 900),
        title="(a) Average Weighted Cost",
        ylabel="Weighted Cost (Lower is Better)",
        categories=short_names,
        values=[d12[a]["avg_cost"] for a in algos],
        colors=bar_cols,
        fmt="{:.2f}",
    )
    draw_bar_panel(
        draw, (820, 20, 1600, 900),
        title="(b) Average Energy (J)",
        ylabel="Energy per Task (J)",
        categories=short_names,
        values=[d12[a]["avg_energy_j"] for a in algos],
        colors=bar_cols,
        fmt="{:.2f}",
    )
    draw_bar_panel(
        draw, (1620, 20, 2380, 900),
        title="(c) Uplink Data Reduction (%)",
        ylabel="Transmitted Volume Saved (%)",
        categories=short_names,
        values=[d12[a]["tx_reduction_pct"] for a in algos],
        colors=bar_cols,
        fmt="{:.1f}%",
    )
    save_downsampled(img, os.path.join(fig_dir, "fig5_default_scenario_comparison.png"))
    print(f"Generated 5 figures in {fig_dir}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    generate_all_figures(
        os.path.join(base_dir, "results", "experiment_results.json"),
        os.path.join(base_dir, "figures"),
    )
