"""Work out what each autoencoder feature responds to.

A feature is only interesting if you can say what it fires on. This runs the
model and the autoencoder over held-out text, keeps the strongest activating
contexts for every feature, and exports them for the browser.

No claim is made that a feature is "the X feature". What is exported is
evidence: here is what it fired on, here is how often. The reading is left to
whoever looks at it.

Two passes, deliberately. The first scores every position and remembers only
which sequence and position won, which costs nothing to store. The second
recomputes activations for the handful of sequences that were actually
selected, so the full activation tensor never has to be kept.
"""

from __future__ import annotations

import heapq
import json
from pathlib import Path

import numpy as np
import torch


def decode_tokens(tokenizer, ids) -> list[str]:
    """Decode each token on its own so the browser can colour them."""
    return [tokenizer.decode([int(i)]) or "·" for i in ids]


@torch.no_grad()
def _feature_activations(model, sae, x: torch.Tensor, layer: int) -> torch.Tensor:
    """Encode the residual stream, on the same scale the autoencoder saw.

    The autoencoder was trained on activations rescaled to a standard norm.
    Skipping that here would feed it inputs four times smaller than anything
    in training, and every feature would look dead.
    """
    residual = model.residual_stream(x, layer) * sae.config.activation_scale
    flat = sae.encode(residual.reshape(-1, residual.shape[-1]))
    return flat.reshape(residual.shape[0], residual.shape[1], -1)


@torch.no_grad()
def scan(model, sae, stream, layer: int, sequences: int, batch_size: int, top_k: int):
    """Pass one: density, peak activation, and the best positions per feature."""
    n_features = sae.config.n_features
    heaps: list[list] = [[] for _ in range(n_features)]
    fire_counts = np.zeros(n_features, dtype=np.int64)
    peak = np.zeros(n_features, dtype=np.float32)
    token_ids: list[np.ndarray] = []
    total_tokens = 0
    tie_break = 0

    model.eval()
    offset = 0
    while len(token_ids) < sequences:
        got = stream.sequential(batch_size, offset)
        if got is None:
            break
        x, _ = got
        offset += batch_size * stream.block_size
        base = len(token_ids)
        for row in range(x.shape[0]):
            token_ids.append(x[row].numpy().astype(np.int32))

        features = _feature_activations(model, sae, x, layer)
        flat = features.reshape(-1, n_features)
        total_tokens += flat.shape[0]
        fire_counts += (flat > 0).sum(0).numpy().astype(np.int64)
        peak = np.maximum(peak, flat.max(0).values.numpy())

        best_values, best_positions = features.max(dim=1)
        for row in range(features.shape[0]):
            values = best_values[row]
            for feature in torch.nonzero(values > 1e-5).flatten().tolist():
                value = float(values[feature])
                heap = heaps[feature]
                item = (value, tie_break, base + row, int(best_positions[row, feature]))
                tie_break += 1
                if len(heap) < top_k:
                    heapq.heappush(heap, item)
                elif value > heap[0][0]:
                    heapq.heapreplace(heap, item)

    density = fire_counts / max(total_tokens, 1)
    return heaps, density, peak, token_ids, total_tokens


def choose(
    heaps,
    density: np.ndarray,
    peak: np.ndarray,
    limit: int,
    min_density: float,
    max_density: float,
) -> list[int]:
    """Keep features that are selective enough to mean something.

    A feature firing on 40% of tokens carries almost no information, and one
    that never fires carries none either.
    """
    candidates = [
        index
        for index in range(len(heaps))
        if heaps[index] and min_density <= density[index] <= max_density
    ]
    candidates.sort(key=lambda i: -(peak[i] * (1.0 - density[i])))
    return candidates[:limit]


@torch.no_grad()
def contexts(
    model,
    sae,
    tokenizer,
    chosen: list[int],
    heaps,
    token_ids: list[np.ndarray],
    layer: int,
    context: int,
    batch_size: int,
) -> dict[int, list[dict]]:
    """Pass two: rebuild the winning windows with their per-token activations."""
    wanted: dict[int, list[tuple[int, int, float]]] = {}
    for feature in chosen:
        for value, _, sequence, position in heaps[feature]:
            wanted.setdefault(sequence, []).append((feature, position, value))

    out: dict[int, list[dict]] = {feature: [] for feature in chosen}
    sequences = sorted(wanted)
    for start in range(0, len(sequences), batch_size):
        group = sequences[start : start + batch_size]
        x = torch.from_numpy(np.stack([token_ids[i] for i in group]).astype(np.int64))
        features = _feature_activations(model, sae, x, layer)
        for row, sequence in enumerate(group):
            for feature, position, value in wanted[sequence]:
                left = max(0, position - context + 1)
                window = token_ids[sequence][left : position + 1]
                strip = features[row, left : position + 1, feature]
                out[feature].append(
                    {
                        "a": round(float(value), 4),
                        "t": decode_tokens(tokenizer, window),
                        "v": [round(float(v), 3) for v in strip],
                        "p": int(len(window) - 1),
                    }
                )
    for feature in out:
        out[feature].sort(key=lambda item: -item["a"])
    return out


def build(
    model,
    sae,
    stream,
    tokenizer,
    layer: int,
    out_path: Path,
    model_summary: dict,
    sae_summary: dict,
    sequences: int = 512,
    batch_size: int = 16,
    top_k: int = 8,
    context: int = 24,
    limit: int = 512,
    min_density: float = 1e-4,
    max_density: float = 0.08,
) -> dict:
    heaps, density, peak, token_ids, total_tokens = scan(
        model, sae, stream, layer, sequences, batch_size, top_k
    )
    chosen = choose(heaps, density, peak, limit, min_density, max_density)
    windows = contexts(
        model, sae, tokenizer, chosen, heaps, token_ids, layer, context, batch_size
    )

    records = [
        {
            "id": int(feature),
            "density": float(round(density[feature], 6)),
            "max": float(round(peak[feature], 4)),
            "examples": windows[feature],
        }
        for feature in chosen
    ]

    stats = {
        "n_features": len(heaps),
        "alive": int((density > 0).sum()),
        "too_common": int((density > max_density).sum()),
        "too_rare": int(((density > 0) & (density < min_density)).sum()),
        "shown": len(records),
        "tokens_scanned": int(total_tokens),
        "layer": layer,
        "min_density": min_density,
        "max_density": max_density,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {"model": model_summary, "sae": sae_summary, "stats": stats, "features": records}
        )
    )
    return stats
