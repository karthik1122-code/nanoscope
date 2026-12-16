import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanoscope.model import Config
from nanoscope.train import TrainConfig, train

p = argparse.ArgumentParser()
p.add_argument("--out", default="runs/base")
p.add_argument("--data", default="data/tokens")
p.add_argument("--n-layer", type=int, default=6)
p.add_argument("--n-head", type=int, default=6)
p.add_argument("--n-kv-head", type=int, default=2)
p.add_argument("--n-embd", type=int, default=192)
p.add_argument("--block-size", type=int, default=256)
p.add_argument("--vocab-size", type=int, default=8192)
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--max-tokens", type=int, default=20_000_000)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--grad-accum", type=int, default=1)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--eval-every", type=int, default=250)
p.add_argument("--log-every", type=int, default=25)
p.add_argument("--threads", type=int, default=0)
p.add_argument("--seed", type=int, default=1337)
a = p.parse_args()

mc = Config(vocab_size=a.vocab_size, block_size=a.block_size, n_layer=a.n_layer,
            n_head=a.n_head, n_kv_head=a.n_kv_head, n_embd=a.n_embd, dropout=a.dropout)
tc = TrainConfig(data_dir=a.data, out_dir=a.out, max_tokens=a.max_tokens,
                 batch_size=a.batch_size, grad_accum=a.grad_accum, learning_rate=a.lr,
                 eval_every=a.eval_every, log_every=a.log_every, threads=a.threads, seed=a.seed)
print(json.dumps(train(mc, tc), indent=2))
