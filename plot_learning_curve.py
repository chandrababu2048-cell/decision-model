"""Pure-Python PNG chart generator that reads ONLY learning_curve.csv.

Uses only Python standard library modules (csv, math, pathlib, struct, zlib)
to render a crisp RGB PNG diagram without matplotlib, Pillow, or external tools.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import struct
import zlib
from typing import Dict, List, Tuple


Color = Tuple[int, int, int]

# Minimal 5x7 bitmap font (columns packed or row strings) for crisp labels.
FONT_5X7: Dict[str, Tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
}


class Canvas:
    """Simple RGB pixel canvas with PNG encoding."""

    def __init__(self, width: int, height: int, bg: Color = (255, 255, 255)) -> None:
        self.width = width
        self.height = height
        self.pixels = bytearray(bg * (width * height))

    def set_pixel(self, x: int, y: int, color: Color) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            idx = (y * self.width + x) * 3
            self.pixels[idx] = color[0]
            self.pixels[idx + 1] = color[1]
            self.pixels[idx + 2] = color[2]

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color: Color) -> None:
        for y in range(max(0, y0), min(self.height, y1 + 1)):
            for x in range(max(0, x0), min(self.width, x1 + 1)):
                self.set_pixel(x, y, color)

    def draw_rect(self, x0: int, y0: int, x1: int, y1: int, color: Color) -> None:
        self.draw_line(x0, y0, x1, y0, color, thickness=1)
        self.draw_line(x1, y0, x1, y1, color, thickness=1)
        self.draw_line(x1, y1, x0, y1, color, thickness=1)
        self.draw_line(x0, y1, x0, y0, color, thickness=1)

    def draw_circle(self, cx: int, cy: int, radius: int, color: Color) -> None:
        r2 = radius * radius
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= r2:
                    self.set_pixel(cx + dx, cy + dy, color)

    def draw_line(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: Color,
        thickness: int = 2,
        dashed: bool = False,
    ) -> None:
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(dist * 2))
        half = max(0, thickness // 2)
        for i in range(steps + 1):
            t = i / steps
            if dashed and (int(i * 0.5) // 6) % 2 == 1:
                continue
            px = int(round(x0 + (x1 - x0) * t))
            py = int(round(y0 + (y1 - y0) * t))
            for dy in range(-half, half + 1):
                for dx in range(-half, half + 1):
                    self.set_pixel(px + dx, py + dy, color)

    def draw_text(
        self, x: int, y: int, text: str, color: Color, scale: int = 2
    ) -> None:
        cursor_x = x
        for ch in text.upper():
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            for row_idx, row in enumerate(glyph):
                for col_idx, bit in enumerate(row):
                    if bit == "1":
                        for sy in range(scale):
                            for sx in range(scale):
                                self.set_pixel(
                                    cursor_x + col_idx * scale + sx,
                                    y + row_idx * scale + sy,
                                    color,
                                )
            cursor_x += 6 * scale

    def text_width(self, text: str, scale: int = 2) -> int:
        if not text:
            return 0
        return len(text) * 6 * scale - scale

    def to_png_bytes(self) -> bytes:
        def chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack("!I", len(data))
                + tag
                + data
                + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        ihdr = struct.pack("!IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        stride = self.width * 3
        raw = bytearray()
        for y in range(self.height):
            raw.append(0)  # filter type 0 (None)
            start = y * stride
            raw.extend(self.pixels[start : start + stride])
        idat = zlib.compress(bytes(raw), level=9)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", idat)
            + chunk(b"IEND", b"")
        )


def load_csv(csv_path: Path) -> List[Dict[str, float]]:
    """Load round, accuracy, reply_now_probability, check_memory_probability."""
    rows: List[Dict[str, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "round": float(row["round"]),
                    "accuracy": float(row["accuracy"]),
                    "reply_now_probability": float(row["reply_now_probability"]),
                    "check_memory_probability": float(row["check_memory_probability"]),
                }
            )
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    return rows


def render_learning_curve(csv_path: Path, png_path: Path) -> None:
    """Render learning_curve.png solely from learning_curve.csv."""
    rows = load_csv(csv_path)

    width, height = 980, 580
    margin_left, margin_right = 95, 50
    margin_top, margin_bottom = 95, 90
    plot_x0 = margin_left
    plot_y0 = margin_top
    plot_x1 = width - margin_right
    plot_y1 = height - margin_bottom
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0

    canvas = Canvas(width, height, bg=(250, 251, 253))
    canvas.fill_rect(plot_x0, plot_y0, plot_x1, plot_y1, (255, 255, 255))

    # Colors
    ink = (30, 36, 48)
    muted = (100, 110, 125)
    grid_color = (228, 232, 238)
    threshold_color = (160, 168, 180)
    acc_color = (28, 92, 173)
    mem_color = (24, 138, 78)
    rep_color = (214, 102, 24)

    min_round = min(r["round"] for r in rows)
    max_round = max(r["round"] for r in rows)
    round_span = max(1.0, max_round - min_round)

    def x_px(round_val: float) -> int:
        return int(round(plot_x0 + ((round_val - min_round) / round_span) * plot_w))

    def y_px(val: float) -> int:
        clamped = max(0.0, min(1.0, val))
        return int(round(plot_y1 - clamped * plot_h))

    # Horizontal gridlines and Y ticks (0.0 to 1.0 by 0.2)
    for step in range(0, 11, 2):
        val = step / 10.0
        py = y_px(val)
        canvas.draw_line(plot_x0, py, plot_x1, py, grid_color, thickness=1)
        label = f"{val:.1f}"
        lw = canvas.text_width(label, scale=2)
        canvas.draw_text(plot_x0 - lw - 12, py - 7, label, muted, scale=2)

    # Decision threshold line at y = 0.5
    py_thresh = y_px(0.5)
    canvas.draw_line(plot_x0, py_thresh, plot_x1, py_thresh, threshold_color, thickness=1, dashed=True)
    thresh_label = "THRESHOLD 0.50"
    thresh_w = canvas.text_width(thresh_label, scale=1)
    canvas.draw_text(plot_x1 - thresh_w - 10, py_thresh - 12, thresh_label, threshold_color, scale=1)

    # Vertical gridlines and X ticks
    for row in rows:
        rx = x_px(row["round"])
        canvas.draw_line(rx, plot_y0, rx, plot_y1, grid_color, thickness=1)
        r_label = str(int(row["round"]))
        lw = canvas.text_width(r_label, scale=2)
        canvas.draw_text(rx - lw // 2, plot_y1 + 14, r_label, muted, scale=2)

    # Plot border
    canvas.draw_rect(plot_x0, plot_y0, plot_x1, plot_y1, ink)

    # Plot series
    series_specs = [
        ("reply_now_probability", rep_color, 3, True),
        ("check_memory_probability", mem_color, 3, False),
        ("accuracy", acc_color, 4, False),
    ]
    for key, color, thickness, dashed in series_specs:
        pts = [(x_px(r["round"]), y_px(r[key])) for r in rows]
        for idx in range(len(pts) - 1):
            canvas.draw_line(
                pts[idx][0],
                pts[idx][1],
                pts[idx + 1][0],
                pts[idx + 1][1],
                color,
                thickness=thickness,
                dashed=dashed,
            )
        for px, py in pts:
            canvas.draw_circle(px, py, radius=5, color=color)

    # Direct value annotations for accuracy points
    for r in rows:
        px = x_px(r["round"])
        py = y_px(r["accuracy"])
        txt = f"{r['accuracy']:.3f}"
        tw = canvas.text_width(txt, scale=1)
        label_x = max(plot_x0 + 6, min(plot_x1 - tw - 6, px - tw // 2))
        offset_y = 14 if (r["round"] == 0 or py <= plot_y0 + 25) else -16
        canvas.draw_text(label_x, py + offset_y, txt, acc_color, scale=1)

    # Title and subtitle
    title = "CLOSED-LOOP DECISION MODEL LEARNING CURVE"
    title_x = (width - canvas.text_width(title, scale=2)) // 2
    canvas.draw_text(title_x, 22, title, ink, scale=2)

    subtitle = "SOURCE: LEARNING_CURVE.CSV (200 SYNTHETIC SCENARIOS, 0.5/0.5/0.5 PROBE)"
    sub_x = (width - canvas.text_width(subtitle, scale=1)) // 2
    canvas.draw_text(sub_x, 54, subtitle, muted, scale=1)

    # Axis titles
    x_title = "CORRECTION ROUND (0 = BEFORE LEARNING)"
    canvas.draw_text(
        plot_x0 + (plot_w - canvas.text_width(x_title, scale=2)) // 2,
        height - 34,
        x_title,
        ink,
        scale=2,
    )
    canvas.draw_text(14, plot_y0 - 24, "SCORE / PROB", ink, scale=1)

    # Legend box in clean lower-right region (y around 0.05..0.32)
    leg_x0 = plot_x1 - 320
    leg_y0 = plot_y1 - 110
    leg_x1 = plot_x1 - 18
    leg_y1 = plot_y1 - 18
    canvas.fill_rect(leg_x0, leg_y0, leg_x1, leg_y1, (248, 250, 252))
    canvas.draw_rect(leg_x0, leg_y0, leg_x1, leg_y1, muted)

    legend_items = [
        ("ACCURACY (200 SCENARIOS)", acc_color, False),
        ("CHECK_MEMORY_PROBABILITY", mem_color, False),
        ("REPLY_NOW_PROBABILITY", rep_color, True),
    ]
    for idx, (label, color, dashed) in enumerate(legend_items):
        ly = leg_y0 + 22 + idx * 28
        canvas.draw_line(leg_x0 + 16, ly, leg_x0 + 52, ly, color, thickness=3, dashed=dashed)
        canvas.draw_circle(leg_x0 + 34, ly, radius=4, color=color)
        canvas.draw_text(leg_x0 + 64, ly - 5, label, ink, scale=1)

    png_path.write_bytes(canvas.to_png_bytes())


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    render_learning_curve(root / "learning_curve.csv", root / "learning_curve.png")
    print(f"Generated {root / 'learning_curve.png'} from {root / 'learning_curve.csv'}")
