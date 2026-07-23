from __future__ import annotations

import json
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_PATH = ROOT / "visuals" / "rossmann_dashboard_payload.json"
OUT_DIR = ROOT / "visuals" / "social"

FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

COLORS = {
    "bg": "#f7f6f1",
    "ink": "#17212b",
    "muted": "#68717c",
    "grid": "#d9dedc",
    "teal": "#1f887c",
    "teal_dark": "#0f5d57",
    "blue": "#527aa3",
    "amber": "#c78f33",
    "rose": "#b7656b",
    "panel": "#ffffff",
    "panel_alt": "#eef5f2",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: str,
    max_width: int,
    line_gap: int = 8,
) -> int:
    x, y = xy
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if text_size(draw, candidate, fnt)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    line_h = text_size(draw, "Ag", fnt)[1]
    for line in lines:
        draw.text((x, y), line, font=fnt, fill=fill)
        y += line_h + line_gap
    return y


def pill(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str, text: str, text_fill: str) -> None:
    draw.rounded_rectangle(box, radius=14, fill=fill)
    fnt = font(25, True)
    tw, th = text_size(draw, text, fnt)
    x = box[0] + (box[2] - box[0] - tw) // 2
    y = box[1] + (box[3] - box[1] - th) // 2 - 2
    draw.text((x, y), text, font=fnt, fill=text_fill)


def panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str = "panel") -> None:
    draw.rounded_rectangle(box, radius=8, fill=COLORS[fill])


def metric_block(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    value: str,
    label: str,
    accent: str,
) -> None:
    panel(draw, box, "panel")
    x1, y1, x2, _ = box
    draw.rectangle((x1, y1, x1 + 10, box[3]), fill=accent)
    draw.text((x1 + 30, y1 + 20), value, font=font(38, True), fill=COLORS["ink"])
    draw_wrapped(draw, (x1 + 30, y1 + 72), label, font(20), COLORS["muted"], x2 - x1 - 58, 4)


def model_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    rows: list[dict],
    title: str,
    compact: bool = False,
) -> None:
    panel(draw, box)
    x1, y1, x2, y2 = box
    draw.text((x1 + 26, y1 + 22), title, font=font(28 if not compact else 24, True), fill=COLORS["ink"])
    plot_x = x1 + (260 if not compact else 220)
    plot_y = y1 + 86
    plot_w = x2 - plot_x - 40
    bar_h = 42 if not compact else 36
    gap = 28 if not compact else 22
    max_val = max(row["rmspe"] for row in rows)
    colors = [COLORS["teal"], COLORS["blue"], "#90aaa8", "#b8b1a6"]
    label_map = {
        "hist_gradient_boosting_store_history": "HistGB + store history",
        "ridge_log_sales": "Ridge log-sales",
        "hist_gradient_boosting": "HistGB",
        "random_forest_sampled": "Random forest",
    }

    for i, row in enumerate(rows):
        y = plot_y + i * (bar_h + gap)
        label = label_map.get(row["model"], row["model"])
        draw.text((x1 + 26, y + 7), label, font=font(19 if compact else 21), fill=COLORS["muted"])
        for tick in [0.16, 0.20, 0.24, 0.28]:
            tx = plot_x + int(plot_w * tick / max_val)
            draw.line((tx, plot_y - 12, tx, y2 - 30), fill=COLORS["grid"], width=1)
        bw = int(plot_w * row["rmspe"] / max_val)
        draw.rounded_rectangle((plot_x, y, plot_x + bw, y + bar_h), radius=4, fill=colors[i % len(colors)])
        draw.text((plot_x + bw + 12, y + 7), f"{row['rmspe']:.3f}", font=font(20 if compact else 22, True), fill=COLORS["ink"])
    if not compact:
        draw.text((plot_x, y2 - 30), "RMSPE, lower is better", font=font(18), fill=COLORS["muted"])


def feature_chart(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    rows: list[dict],
    title: str,
    compact: bool = False,
) -> None:
    panel(draw, box)
    x1, y1, x2, y2 = box
    draw.text((x1 + 26, y1 + 22), title, font=font(28 if not compact else 24, True), fill=COLORS["ink"])
    rows = rows[:5] if compact else rows[:6]
    max_val = max(row["importance_mean"] for row in rows)
    plot_x = x1 + (235 if not compact else 205)
    plot_y = y1 + 88
    plot_w = x2 - plot_x - 46
    bar_h = 35 if not compact else 27
    gap = 21 if not compact else 18
    colors = [COLORS["teal"], COLORS["amber"], COLORS["blue"], COLORS["teal_dark"], "#7c8b9c", COLORS["rose"]]
    label_map = {
        "StoreMeanLogSales": "Store history",
        "Promo": "Promo",
        "DayOfWeek": "Weekday",
        "StoreMeanSales": "Mean sales",
        "StoreType": "Store type",
        "CompetitionDistance": "Competition",
    }
    for i, row in enumerate(rows):
        y = plot_y + i * (bar_h + gap)
        label = label_map.get(row["feature"], row["feature"])
        draw.text((x1 + 26, y + 5), label, font=font(20 if not compact else 18), fill=COLORS["muted"])
        bw = int(plot_w * row["importance_mean"] / max_val)
        draw.rounded_rectangle((plot_x, y, plot_x + bw, y + bar_h), radius=4, fill=colors[i])
        draw.text(
            (plot_x + bw + 10, y + 4),
            f"{row['importance_mean']:.3f}",
            font=font(18 if compact else 20, True),
            fill=COLORS["ink"],
        )


def footer(draw: ImageDraw.ImageDraw, width: int, y: int) -> None:
    text = "Kaggle Rossmann Store Sales | Python, sklearn, time-based validation"
    tw, _ = text_size(draw, text, font(20))
    draw.text(((width - tw) // 2, y), text, font=font(20), fill=COLORS["muted"])


def render_twitter(payload: dict) -> Path:
    w, h = 1600, 900
    img = Image.new("RGB", (w, h), COLORS["bg"])
    draw = ImageDraw.Draw(img)
    overview = payload["overview"]

    draw.text((92, 58), "Rossmann Store Sales Forecasting", font=font(58, True), fill=COLORS["ink"])
    subtitle = "Retail demand forecasting with promos, calendar patterns, store metadata, and time-based validation"
    draw.text((96, 130), subtitle, font=font(26), fill=COLORS["muted"])
    pill(draw, (1280, 52, 1500, 132), COLORS["teal"], "RMSPE 0.156", "#ffffff")

    metrics = [
        (f"{overview['train_rows']:,}", "training rows", COLORS["teal"]),
        (f"{overview['stores']:,}", "stores", COLORS["blue"]),
        ("+38.8%", "average promo lift", COLORS["amber"]),
        ("July 2015", "validation window", COLORS["rose"]),
    ]
    x = 94
    for value, label, accent in metrics:
        metric_block(draw, (x, 190, x + 330, 330), value, label, accent)
        x += 354

    feature_chart(draw, (94, 376, 748, 790), payload["feature_importance"], "Strongest model signals")
    model_chart(draw, (790, 376, 1506, 790), payload["model_results"], "Model comparison")
    footer(draw, w, 835)

    out = OUT_DIR / "rossmann-twitter-card.png"
    img.save(out, quality=95)
    return out


def render_linkedin(payload: dict) -> Path:
    w, h = 1200, 1200
    img = Image.new("RGB", (w, h), COLORS["bg"])
    draw = ImageDraw.Draw(img)
    overview = payload["overview"]

    draw.text((76, 64), "Rossmann Store", font=font(58, True), fill=COLORS["ink"])
    draw.text((76, 126), "Sales Forecasting", font=font(58, True), fill=COLORS["ink"])
    draw_wrapped(
        draw,
        (80, 206),
        "A Kaggle retail forecasting project using leakage-aware features and time-based validation.",
        font(26),
        COLORS["muted"],
        720,
        8,
    )
    pill(draw, (890, 74, 1122, 166), COLORS["teal"], "RMSPE 0.156", "#ffffff")

    metric_block(draw, (76, 312, 354, 448), f"{overview['train_rows']:,}", "training rows", COLORS["teal"])
    metric_block(draw, (384, 312, 662, 448), f"{overview['stores']:,}", "stores", COLORS["blue"])
    metric_block(draw, (692, 312, 970, 448), "+38.8%", "average promo lift", COLORS["amber"])

    feature_chart(draw, (76, 496, 1124, 790), payload["feature_importance"], "Feature signal", compact=True)
    model_chart(draw, (76, 830, 1124, 1090), payload["model_results"][:3], "Validation models", compact=True)
    footer(draw, w, 1138)

    out = OUT_DIR / "rossmann-linkedin-card.png"
    img.save(out, quality=95)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    paths = [render_twitter(payload), render_linkedin(payload)]
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
