"""Train a sparse autoencoder on a checkpoint's residual stream, then export
the feature evidence for the browser."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from nanoscope.model import GPT, Config
from nanoscope.data import TokenStream, load_tokenizer
from nanoscope.sae import SAEConfig, SparseAutoencoder, collect_activations, train_sae
from nanoscope import features as F

p = argparse.ArgumentParser()
p.add_argument("--run", default="runs/medium")
p.add_argument("--data", default="data/tokens")
p.add_argument("--tokenizer", default="data/tokenizer.json")
p.add_argument("--layer", type=int, default=3)
p.add_argument("--expansion", type=int, default=16)
p.add_argument("--l1", type=float, default=3e-4)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--activations", type=int, default=400000)
p.add_argument("--sequences", type=int, default=384)
p.add_argument("--limit", type=int, default=512)
p.add_argument("--threads", type=int, default=2)
p.add_argument("--batch", type=int, default=2048)
p.add_argument("--resample", type=int, default=800)
p.add_argument("--out", default=None)
a = p.parse_args()

torch.set_num_threads(a.threads)
run = Path(a.run)
out = Path(a.out) if a.out else run
ckpt = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
model = GPT(Config(**ckpt["model_config"]))
model.load_state_dict(ckpt["model"])
model.eval()
print(f"loaded {run} at step {ckpt['step']} (val {ckpt['val_loss']:.4f})")

val = TokenStream(Path(a.data) / "val.bin", model.config.block_size)
tokenizer = load_tokenizer(Path(a.tokenizer))

print(f"collecting {a.activations:,} activations from layer {a.layer}")
buffer = collect_activations(model, val, a.layer, a.activations)
print(f"  buffer holds {buffer.size:,}")

cfg = SAEConfig(d_model=model.config.n_embd, expansion=a.expansion,
                l1_coefficient=a.l1, steps=a.steps, batch_size=a.batch,
                resample_every=a.resample)
summary = train_sae(buffer, cfg, out)
print(json.dumps(summary, indent=2))

sae = SparseAutoencoder(cfg)
sae.load_state_dict(torch.load(out / "sae.pt", map_location="cpu")["sae"])
sae.eval()

model_summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
stats = F.build(model, sae, val, tokenizer, a.layer, out / "features.json",
                model_summary, summary, sequences=a.sequences, limit=a.limit)
print(json.dumps(stats, indent=2))
