"""A sparse autoencoder over the residual stream.

The residual stream is dense: every direction carries a bit of everything, and
individual neurons respond to unrelated things because the model packs more
concepts than it has dimensions. A sparse autoencoder looks for an
overcomplete basis in which only a handful of directions are active at a time,
on the bet that those directions are closer to what the model is actually
representing.

Nothing here guarantees the features are meaningful. That claim has to be
earned by looking at what they fire on, which is what features.py is for.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SAEConfig:
    d_model: int = 192
    expansion: int = 16
    l1_coefficient: float = 3e-4
    learning_rate: float = 1e-3
    batch_size: int = 2048
    steps: int = 3000
    warmup_steps: int = 200
    # A feature that has not fired for this many steps is considered dead and
    # is re-aimed at an input the dictionary currently reconstructs badly.
    dead_after_steps: int = 400
    resample_every: int = 0
    seed: int = 7
    # Activations are rescaled so their mean L2 norm is sqrt(d_model) before
    # training. Without this the useful range of l1_coefficient depends on
    # whatever scale the residual stream happens to have at the chosen layer,
    # and a value tuned on one model means nothing on another.
    activation_scale: float = 1.0

    @property
    def n_features(self) -> int:
        return self.d_model * self.expansion


def normalising_scale(activations: "torch.Tensor", d_model: int) -> float:
    """Factor that puts the mean activation norm at sqrt(d_model)."""
    mean_norm = activations.norm(dim=-1).mean().item()
    if mean_norm < 1e-9:
        return 1.0
    return (d_model**0.5) / mean_norm


class SparseAutoencoder(nn.Module):
    def __init__(self, config: SAEConfig) -> None:
        super().__init__()
        self.config = config
        d, f = config.d_model, config.n_features

        self.b_dec = nn.Parameter(torch.zeros(d))
        self.W_enc = nn.Parameter(torch.empty(d, f))
        self.b_enc = nn.Parameter(torch.zeros(f))
        self.W_dec = nn.Parameter(torch.empty(f, d))

        nn.init.kaiming_uniform_(self.W_dec, a=5**0.5)
        self.normalise_decoder()
        # Start the encoder as the transpose of the decoder: each feature
        # begins by detecting the direction it will write.
        with torch.no_grad():
            self.W_enc.copy_(self.W_dec.t())

    @torch.no_grad()
    def normalise_decoder(self) -> None:
        """Keep every decoder direction unit length.

        Without this the L1 penalty is trivially satisfied by shrinking
        activations and growing the decoder columns to compensate, and the
        sparsity number becomes meaningless.
        """
        self.W_dec.data /= self.W_dec.data.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        return features @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        features = self.encode(x)
        reconstruction = self.decode(features)
        return reconstruction, features

    def loss(self, x: torch.Tensor):
        reconstruction, features = self(x)
        mse = (reconstruction - x).pow(2).sum(-1).mean()
        # L1 is weighted by the decoder norm so the penalty measures how much
        # each feature actually contributes to the output.
        sparsity = (features * self.W_dec.norm(dim=-1)).sum(-1).mean()
        return mse + self.config.l1_coefficient * sparsity, mse, sparsity, features


class ActivationBuffer:
    """Collects residual-stream activations and hands them back shuffled.

    Activations from one sequence are highly correlated, so feeding them to
    the autoencoder in order would make each batch nearly a single example.
    The buffer mixes many sequences before anything is sampled.
    """

    def __init__(self, capacity: int, d_model: int, seed: int = 0) -> None:
        self.store = torch.empty(capacity, d_model)
        self.capacity = capacity
        self.size = 0
        self.generator = torch.Generator().manual_seed(seed)

    def add(self, activations: torch.Tensor) -> None:
        flat = activations.reshape(-1, activations.shape[-1]).detach().float()
        room = self.capacity - self.size
        take = min(room, flat.shape[0])
        if take > 0:
            self.store[self.size : self.size + take] = flat[:take]
            self.size += take

    @property
    def full(self) -> bool:
        return self.size >= self.capacity

    def sample(self, batch_size: int) -> torch.Tensor:
        index = torch.randint(0, self.size, (batch_size,), generator=self.generator)
        return self.store[index]


def collect_activations(model, stream, layer: int, target: int, batch_size: int = 16):
    """Run the model over the corpus and keep the residual stream at `layer`."""
    buffer = ActivationBuffer(target, model.config.n_embd)
    offset = 0
    model.eval()
    while not buffer.full:
        got = stream.sequential(batch_size, offset)
        if got is None:
            break
        x, _ = got
        offset += batch_size * stream.block_size
        with torch.no_grad():
            buffer.add(model.residual_stream(x, layer))
    return buffer


def train_sae(buffer: ActivationBuffer, config: SAEConfig, out_dir: Path) -> dict:
    torch.manual_seed(config.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    sae = SparseAutoencoder(config)
    optimizer = torch.optim.Adam(sae.parameters(), lr=config.learning_rate, betas=(0.9, 0.999))

    # A feature's "age" is how many steps since it last fired.
    age = torch.zeros(config.n_features)
    log_path = out_dir / "sae_log.jsonl"
    log_file = log_path.open("w")
    started = time.time()

    # Variance of the activations, for the fraction-of-variance-explained
    # number that makes the reconstruction error interpretable.
    # Put the activations on a standard scale, then keep the factor so the
    # same transform can be applied whenever this autoencoder is used again.
    if config.activation_scale == 1.0:
        probe = buffer.sample(min(16384, buffer.size))
        config.activation_scale = normalising_scale(probe, config.d_model)
    buffer.store[: buffer.size] *= config.activation_scale

    sample = buffer.sample(min(8192, buffer.size))
    total_variance = (sample - sample.mean(0)).pow(2).sum(-1).mean().item()

    history = []
    for step in range(config.steps):
        lr = config.learning_rate * min(1.0, (step + 1) / max(1, config.warmup_steps))
        for group in optimizer.param_groups:
            group["lr"] = lr

        x = buffer.sample(config.batch_size)
        loss, mse, sparsity, features = sae.loss(x)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Remove the gradient component along each decoder direction, so the
        # renormalisation below does not silently undo part of the step.
        with torch.no_grad():
            projection = (sae.W_dec.grad * sae.W_dec).sum(-1, keepdim=True)
            sae.W_dec.grad -= projection * sae.W_dec
        optimizer.step()
        sae.normalise_decoder()

        fired = (features > 0).any(0)
        age = torch.where(fired, torch.zeros_like(age), age + 1)

        if config.resample_every and (step + 1) % config.resample_every == 0:
            dead = age > config.dead_after_steps
            if dead.any():
                with torch.no_grad():
                    candidates = buffer.sample(min(4096, buffer.size))
                    error = (candidates - sae(candidates)[0]).pow(2).sum(-1)
                    worst = candidates[torch.topk(error, int(dead.sum())).indices]
                    direction = worst - sae.b_dec
                    direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    sae.W_dec.data[dead] = direction
                    sae.W_enc.data[:, dead] = direction.t() * 0.2
                    sae.b_enc.data[dead] = 0.0
                    age[dead] = 0

        if step % 100 == 0 or step == config.steps - 1:
            with torch.no_grad():
                l0 = (features > 0).float().sum(-1).mean().item()
                explained = 1.0 - mse.item() / max(total_variance, 1e-9)
                dead = int((age > config.dead_after_steps).sum())
            record = {
                "step": step,
                "loss": round(loss.item(), 4),
                "mse": round(mse.item(), 4),
                "l0": round(l0, 2),
                "variance_explained": round(explained, 4),
                "dead_features": dead,
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            history.append(record)
            print(
                f"sae step {step:5d}  loss {loss.item():.4f}  L0 {l0:6.2f}  "
                f"explained {explained:.3f}  dead {dead}",
                flush=True,
            )

    log_file.close()
    with torch.no_grad():
        x = buffer.sample(min(16384, buffer.size))
        reconstruction, features = sae(x)
        mse = (reconstruction - x).pow(2).sum(-1).mean().item()
        l0 = (features > 0).float().sum(-1).mean().item()
        explained = 1.0 - mse / max(total_variance, 1e-9)
        alive = int(((features > 0).any(0)).sum())

    summary = {
        "n_features": config.n_features,
        "l1_coefficient": config.l1_coefficient,
        "activation_scale": round(config.activation_scale, 5),
        "l0_mean_active": round(l0, 2),
        "variance_explained": round(explained, 4),
        "mse": round(mse, 4),
        "alive_in_final_batch": alive,
        "dead_features": int((age > config.dead_after_steps).sum()),
        "steps": config.steps,
        "wall_seconds": round(time.time() - started, 1),
    }
    torch.save(
        {"sae": sae.state_dict(), "config": asdict(config), "summary": summary},
        out_dir / "sae.pt",
    )
    (out_dir / "sae_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
