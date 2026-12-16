"""Sweep the L1 coefficient.

Sparsity and reconstruction trade against each other, and the useful operating
point is a choice, not a default. Collect activations once, then train a short
autoencoder at each penalty and report the curve.
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from nanoscope.model import GPT, Config
from nanoscope.data import TokenStream
from nanoscope.sae import SAEConfig, SparseAutoencoder, collect_activations, normalising_scale

p = argparse.ArgumentParser()
p.add_argument("--run", default="runs/medium")
p.add_argument("--data", default="data/tokens")
p.add_argument("--layer", type=int, default=3)
p.add_argument("--expansion", type=int, default=16)
p.add_argument("--steps", type=int, default=700)
p.add_argument("--batch", type=int, default=2048)
p.add_argument("--activations", type=int, default=250000)
p.add_argument("--l1", nargs="+", type=float, default=[0.01, 0.03, 0.08, 0.2, 0.5])
p.add_argument("--threads", type=int, default=1)
a = p.parse_args()

torch.set_num_threads(a.threads)
run = Path(a.run)
ckpt = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
model = GPT(Config(**ckpt["model_config"])); model.load_state_dict(ckpt["model"]); model.eval()
val = TokenStream(Path(a.data) / "val.bin", model.config.block_size)
buffer = collect_activations(model, val, a.layer, a.activations)
scale = normalising_scale(buffer.sample(min(16384, buffer.size)), model.config.n_embd)
buffer.store[: buffer.size] *= scale
sample = buffer.sample(min(8192, buffer.size))
variance = (sample - sample.mean(0)).pow(2).sum(-1).mean().item()
print(f"collected {buffer.size:,} activations, scale {scale:.3f}, variance {variance:.3f}", flush=True)

rows = []
for l1 in a.l1:
    cfg = SAEConfig(d_model=model.config.n_embd, expansion=a.expansion,
                    l1_coefficient=l1, steps=a.steps, batch_size=a.batch,
                    activation_scale=scale)
    torch.manual_seed(cfg.seed)
    sae = SparseAutoencoder(cfg)
    opt = torch.optim.Adam(sae.parameters(), lr=cfg.learning_rate)
    started = time.time()
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = cfg.learning_rate * min(1.0, (step + 1) / cfg.warmup_steps)
        x = buffer.sample(cfg.batch_size)
        loss, mse, _, _ = sae.loss(x)
        opt.zero_grad(set_to_none=True); loss.backward()
        with torch.no_grad():
            proj = (sae.W_dec.grad * sae.W_dec).sum(-1, keepdim=True)
            sae.W_dec.grad -= proj * sae.W_dec
        opt.step(); sae.normalise_decoder()
    with torch.no_grad():
        x = buffer.sample(min(16384, buffer.size))
        rec, codes = sae(x)
        mse = (rec - x).pow(2).sum(-1).mean().item()
        l0 = (codes > 0).float().sum(-1).mean().item()
        alive = int((codes > 0).any(0).sum())
    row = {"l1": l1, "l0": round(l0, 2), "variance_explained": round(1 - mse / variance, 4),
           "mse": round(mse, 4), "alive": alive, "seconds": round(time.time() - started, 1)}
    rows.append(row); print(json.dumps(row), flush=True)

Path("docs").mkdir(exist_ok=True)
Path("docs/sae_sweep.json").write_text(json.dumps(rows, indent=2))
