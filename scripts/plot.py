"""Draw the loss curves and the size comparison as plain SVG.

Written by hand rather than with a plotting library so the output is a small
text file that can be committed, diffed and dropped straight into a page.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

W, H = 760, 420
PAD_L, PAD_R, PAD_T, PAD_B = 62, 24, 28, 50
INK = "#15151a"
MUTED = "#6c6c76"
LINE = "#e2e2dc"
SERIES = ["#2536f6", "#c2410c", "#0f766e"]


def read_run(directory: Path) -> dict | None:
    summary_path = directory / "summary.json"
    log_path = directory / "log.jsonl"
    if not summary_path.exists() or not log_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    train, val = [], []
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if "val_loss" in record:
            val.append((record["tokens"], record["val_loss"]))
        elif "train_loss" in record:
            train.append((record["tokens"], record["train_loss"]))
    return {"name": directory.name, "summary": summary, "train": train, "val": val}


def scale(value, lo, hi, out_lo, out_hi):
    if hi == lo:
        return (out_lo + out_hi) / 2
    return out_lo + (value - lo) / (hi - lo) * (out_hi - out_lo)


def axes(x_label: str, y_label: str, x_ticks, y_ticks, x_range, y_range) -> list[str]:
    parts = [
        f'<rect width="{W}" height="{H}" fill="none"/>',
        f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" y2="{H-PAD_B}" stroke="{LINE}"/>',
        f'<line x1="{PAD_L}" y1="{H-PAD_B}" x2="{W-PAD_R}" y2="{H-PAD_B}" stroke="{LINE}"/>',
    ]
    for value, label in x_ticks:
        x = scale(value, x_range[0], x_range[1], PAD_L, W - PAD_R)
        parts.append(
            f'<line x1="{x:.1f}" y1="{H-PAD_B}" x2="{x:.1f}" y2="{H-PAD_B+5}" stroke="{LINE}"/>'
            f'<text x="{x:.1f}" y="{H-PAD_B+21}" fill="{MUTED}" font-size="11" '
            f'font-family="ui-monospace,monospace" text-anchor="middle">{label}</text>'
        )
    for value, label in y_ticks:
        y = scale(value, y_range[0], y_range[1], H - PAD_B, PAD_T)
        parts.append(
            f'<line x1="{PAD_L-5}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" stroke="{LINE}" '
            f'stroke-dasharray="2 4"/>'
            f'<text x="{PAD_L-10}" y="{y+4:.1f}" fill="{MUTED}" font-size="11" '
            f'font-family="ui-monospace,monospace" text-anchor="end">{label}</text>'
        )
    parts.append(
        f'<text x="{(PAD_L+W-PAD_R)/2:.0f}" y="{H-8}" fill="{MUTED}" font-size="12" '
        f'font-family="system-ui,sans-serif" text-anchor="middle">{x_label}</text>'
    )
    parts.append(
        f'<text transform="translate(16 {(PAD_T+H-PAD_B)/2:.0f}) rotate(-90)" fill="{MUTED}" '
        f'font-size="12" font-family="system-ui,sans-serif" text-anchor="middle">{y_label}</text>'
    )
    return parts


def curves_svg(runs: list[dict], out: Path) -> None:
    points = [(x, y) for run in runs for x, y in run["val"]]
    if not points:
        return
    x_lo, x_hi = 0, max(x for x, _ in points)
    y_lo = min(y for _, y in points)
    y_hi = max(y for _, y in points)
    y_lo, y_hi = y_lo - 0.08, y_hi + 0.08

    x_ticks = [(x_hi * f, f"{x_hi*f/1e6:.0f}M") for f in (0, 0.25, 0.5, 0.75, 1.0)]
    step = (y_hi - y_lo) / 4
    y_ticks = [(y_lo + step * i, f"{y_lo + step*i:.2f}") for i in range(5)]

    parts = axes("tokens seen", "validation loss (nats/token)", x_ticks, y_ticks,
                 (x_lo, x_hi), (y_lo, y_hi))
    for index, run in enumerate(sorted(runs, key=lambda r: r["summary"]["parameters"])):
        colour = SERIES[index % len(SERIES)]
        path = " ".join(
            f"{'M' if i == 0 else 'L'}{scale(x, x_lo, x_hi, PAD_L, W-PAD_R):.1f} "
            f"{scale(y, y_lo, y_hi, H-PAD_B, PAD_T):.1f}"
            for i, (x, y) in enumerate(run["val"])
        )
        parts.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2" '
                     f'stroke-linejoin="round"/>')
        last_x, last_y = run["val"][-1]
        label = f'{run["name"]} · {run["summary"]["parameters"]/1e6:.2f}M'
        parts.append(
            f'<text x="{scale(last_x, x_lo, x_hi, PAD_L, W-PAD_R)-6:.1f}" '
            f'y="{scale(last_y, y_lo, y_hi, H-PAD_B, PAD_T)-9:.1f}" fill="{colour}" '
            f'font-size="12" font-family="system-ui,sans-serif" text-anchor="end">{label}</text>'
        )
    out.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="Validation loss against tokens seen for three model sizes">'
        + "".join(parts) + "</svg>"
    )


def sizes_svg(runs: list[dict], out: Path) -> None:
    ordered = sorted(runs, key=lambda r: r["summary"]["parameters"])
    xs = [r["summary"]["parameters"] for r in ordered]
    ys = [r["summary"]["best_val_loss"] for r in ordered]
    if len(xs) < 2:
        return
    import math

    lx = [math.log10(x) for x in xs]
    x_lo, x_hi = min(lx) - 0.12, max(lx) + 0.12
    y_lo, y_hi = min(ys) - 0.06, max(ys) + 0.06

    x_ticks = [(math.log10(x), f"{x/1e6:.2f}M") for x in xs]
    step = (y_hi - y_lo) / 4
    y_ticks = [(y_lo + step * i, f"{y_lo + step*i:.2f}") for i in range(5)]

    parts = axes("non-embedding parameters (log scale)", "best validation loss",
                 x_ticks, y_ticks, (x_lo, x_hi), (y_lo, y_hi))
    path = " ".join(
        f"{'M' if i == 0 else 'L'}{scale(x, x_lo, x_hi, PAD_L, W-PAD_R):.1f} "
        f"{scale(y, y_lo, y_hi, H-PAD_B, PAD_T):.1f}"
        for i, (x, y) in enumerate(zip(lx, ys))
    )
    parts.append(f'<path d="{path}" fill="none" stroke="{SERIES[0]}" stroke-width="2"/>')
    for (x, y, run) in zip(lx, ys, ordered):
        cx = scale(x, x_lo, x_hi, PAD_L, W - PAD_R)
        cy = scale(y, y_lo, y_hi, H - PAD_B, PAD_T)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{SERIES[0]}"/>')
        parts.append(
            f'<text x="{cx:.1f}" y="{cy-13:.1f}" fill="{INK}" font-size="12" '
            f'font-family="system-ui,sans-serif" text-anchor="middle">{run["name"]} {y:.3f}</text>'
        )
    out.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="Best validation loss against model size at a fixed token budget">'
        + "".join(parts) + "</svg>"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["runs/tiny", "runs/small", "runs/medium"])
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()

    runs = [run for run in (read_run(Path(p)) for p in args.runs) if run]
    if not runs:
        raise SystemExit("no finished runs found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    curves_svg(runs, out / "loss-curves.svg")
    sizes_svg(runs, out / "scaling.svg")

    table = []
    for run in sorted(runs, key=lambda r: r["summary"]["parameters"]):
        summary = run["summary"]
        table.append(
            {
                "run": run["name"],
                "parameters": summary["parameters"],
                "tokens": summary["tokens_trained"],
                "val_loss": summary["best_val_loss"],
                "tokens_per_second": round(
                    summary["tokens_trained"] / max(summary["wall_seconds"], 1e-9)
                ),
                "wall_minutes": round(summary["wall_seconds"] / 60, 1),
                "device": summary.get("device", "?"),
            }
        )
    (out / "runs.json").write_text(json.dumps(table, indent=2))
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
