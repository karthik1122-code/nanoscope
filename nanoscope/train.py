"""Training loop.

Deliberately plain: one process, one device, gradient accumulation for the
batch size the hardware cannot hold at once. Every run writes a JSONL log of
step, loss and throughput, because a loss curve you cannot replot later is
not a result.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .data import TokenStream
from .model import GPT, Config


@dataclass
class TrainConfig:
    data_dir: str = "data/tokens"
    out_dir: str = "runs/base"
    max_tokens: int = 20_000_000
    batch_size: int = 32
    grad_accum: int = 1
    learning_rate: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 20
    log_every: int = 25
    seed: int = 1337
    compile_model: bool = False
    threads: int = 0


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def learning_rate_at(step: int, total: int, config: TrainConfig) -> float:
    """Linear warmup, then cosine decay to a floor.

    The warmup is not decoration: Adam's second-moment estimate is garbage for
    the first few dozen steps, and a full learning rate on top of it is how
    runs diverge in the first minute.
    """
    warmup = max(1, int(total * config.warmup_ratio))
    if step < warmup:
        return config.learning_rate * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    floor = config.learning_rate * config.min_lr_ratio
    return floor + 0.5 * (config.learning_rate - floor) * (
        1 + math.cos(math.pi * min(progress, 1.0))
    )


def build_optimizer(model: GPT, config: TrainConfig, device: str):
    """Weight decay on matrices, none on gains and embeddings.

    Decaying a norm's gain or a bias pulls it towards zero for no reason;
    only the weights that actually multiply features should be regularised.
    """
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.dim() >= 2 else no_decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    fused = device == "cuda"
    return torch.optim.AdamW(
        groups,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        fused=fused,
    )


@torch.no_grad()
def evaluate(model: GPT, stream: TokenStream, batches: int, batch_size: int, device: str):
    model.eval()
    losses = []
    offset = 0
    for _ in range(batches):
        got = stream.sequential(batch_size, offset)
        if got is None:
            break
        x, y = got
        offset += batch_size * stream.block_size
        _, loss = model(x.to(device), y.to(device))
        losses.append(loss.item())
    model.train()
    if not losses:
        return float("nan")
    return float(np.mean(losses))


def train(model_config: Config, config: TrainConfig) -> dict:
    torch.manual_seed(config.seed)
    if config.threads:
        torch.set_num_threads(config.threads)

    device = pick_device()
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(config.data_dir)
    train_stream = TokenStream(data_dir / "train.bin", model_config.block_size)
    val_stream = TokenStream(data_dir / "val.bin", model_config.block_size)

    model = GPT(model_config).to(device)
    if config.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    optimizer = build_optimizer(model, config, device)
    # bfloat16 on CUDA: same exponent range as fp32, so no loss scaler.
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device == "cuda"
        else torch.autocast("cpu", enabled=False)
    )

    tokens_per_step = config.batch_size * config.grad_accum * model_config.block_size
    total_steps = max(1, config.max_tokens // tokens_per_step)
    generator = np.random.default_rng(config.seed)

    log_path = out_dir / "log.jsonl"
    log_file = log_path.open("w")
    history = []
    started = time.time()
    window_tokens = 0
    window_started = time.time()
    best_val = float("inf")

    for step in range(total_steps):
        lr = learning_rate_at(step, total_steps, config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        for _ in range(config.grad_accum):
            x, y = train_stream.batch(config.batch_size, generator)
            x, y = x.to(device), y.to(device)
            with autocast:
                _, loss = model(x, y)
            # Scale so the accumulated gradient matches one large batch.
            (loss / config.grad_accum).backward()
            accumulated += loss.item() / config.grad_accum

        if config.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        window_tokens += tokens_per_step

        if step % config.log_every == 0 or step == total_steps - 1:
            elapsed = time.time() - window_started
            throughput = window_tokens / elapsed if elapsed > 0 else 0.0
            window_tokens, window_started = 0, time.time()
            record = {
                "step": step,
                "tokens": (step + 1) * tokens_per_step,
                "train_loss": round(accumulated, 4),
                "lr": round(lr, 6),
                "tokens_per_second": round(throughput, 1),
                "elapsed": round(time.time() - started, 1),
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            history.append(record)
            print(
                f"step {step:5d}/{total_steps}  loss {accumulated:.4f}  "
                f"lr {lr:.2e}  {throughput:,.0f} tok/s",
                flush=True,
            )

        if (step + 1) % config.eval_every == 0 or step == total_steps - 1:
            val_loss = evaluate(
                model, val_stream, config.eval_batches, config.batch_size, device
            )
            record = {
                "step": step,
                "tokens": (step + 1) * tokens_per_step,
                "val_loss": round(val_loss, 4),
            }
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            history.append(record)
            print(f"  val loss {val_loss:.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_config": asdict(model_config),
                        "train_config": asdict(config),
                        "step": step,
                        "val_loss": val_loss,
                    },
                    out_dir / "checkpoint.pt",
                )

    log_file.close()
    summary = {
        "parameters": model.num_parameters(non_embedding=True),
        "parameters_total": model.num_parameters(non_embedding=False),
        "tokens_trained": total_steps * tokens_per_step,
        "best_val_loss": best_val,
        # Bits per byte is comparable across tokenizers; nats per token is not.
        "final_val_loss_nats": best_val,
        "wall_seconds": round(time.time() - started, 1),
        "device": device,
        "steps": total_steps,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
