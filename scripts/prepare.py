"""Train the tokenizer and encode the corpus."""
import argparse, time
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanoscope import data

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", nargs="+", required=True)
parser.add_argument("--out", default="data/tokens")
parser.add_argument("--tokenizer", default="data/tokenizer.json")
parser.add_argument("--vocab-size", type=int, default=8192)
parser.add_argument("--stories", type=int, default=None)
args = parser.parse_args()

paths = [Path(p) for p in args.parquet]
started = time.time()
tok_path = Path(args.tokenizer)
if tok_path.exists():
    tokenizer = data.load_tokenizer(tok_path)
    print(f"tokenizer loaded ({tokenizer.get_vocab_size()} tokens)")
else:
    tokenizer = data.train_tokenizer(paths, tok_path, args.vocab_size)
    print(f"tokenizer trained in {time.time()-started:.0f}s")

meta = data.encode_corpus(paths, tokenizer, Path(args.out), limit=args.stories)
print(meta, f"in {time.time()-started:.0f}s")
