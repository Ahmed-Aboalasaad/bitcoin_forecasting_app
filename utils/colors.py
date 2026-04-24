"""
Color palette for model instances.
"""

MODEL_COLORS = [
    "#F7931A",  # Bitcoin orange
    "#00D4FF",  # Cyan
    "#A855F7",  # Purple
    "#22C55E",  # Green
    "#F43F5E",  # Rose
    "#FB923C",  # Amber
    "#06B6D4",  # Sky
    "#84CC16",  # Lime
    "#E879F9",  # Fuchsia
    "#34D399",  # Emerald
]

HISTORICAL_COLOR = "#94A3B8"   # slate-400 — real data (train + test same color)
TRAIN_SPLIT_COLOR = "#64748B"  # subtle vertical line


def get_color(index: int) -> str:
    return MODEL_COLORS[index % len(MODEL_COLORS)]
