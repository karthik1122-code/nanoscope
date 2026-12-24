# nanoscope

[Look inside it in your browser](https://karthikuppari.vercel.app/nanoscope/)

Train a small GPT on TinyStories, then look inside it with a sparse
autoencoder and read what the features respond to.

Two halves. The first is a transformer written out rather than imported —
rotary position embeddings, grouped-query attention, RMSNorm and a SwiGLU
feed forward, each implemented here so every piece can be explained. The
second takes the trained model's residual stream apart and asks what
directions it is actually using.

Everything below was measured on two CPU cores with no GPU. The same code
runs unchanged on a GPU; only the numbers get bigger.

## Results

**The model.** Three sizes, one corpus, one token budget, one schedule, one
seed. The only thing that changes is the model.

| Run | Non-embedding parameters | Tokens | Validation loss |
|---|---|---|---|
| tiny | 0.30M | 10M | 3.0896 |
| small | 0.74M | 10M | 2.8603 |
| medium | 2.36M | 10M | 2.6041 |

![Validation loss against tokens for the three runs](docs/loss-curves.svg)

Across an 7.7x range of parameters the loss falls close to a straight line
against log parameters: 0.261 nats per natural log of parameters from tiny to
small, 0.222 from small to medium. Three points on two CPU cores is not a
scaling law, and the slight flattening is what you would expect when the token
budget is held fixed while the model grows, but the trend is the one the
literature predicts and it was measured rather than assumed.

![Validation loss against parameter count](docs/scaling.svg)

Throughput is recorded in `docs/runs.json` but is not comparable between runs:
the box has two cores and the runs shared them with other work, so `small` is
the slowest of the three despite being the middle size. Wall time here measures
the machine, not the model.

Loss is nats per token on a held-out slice of 355,000 tokens, with an 8,192
entry byte-level BPE trained on the same corpus. The training set is 70.6M
tokens, so a 10M budget is one pass over about an seventh of it: these models
are deliberately undertrained, and the comparison is between them, not against
anything published.

**The autoencoder.** A 3,072 feature dictionary, 16 times the model's width,
trained on 500,000 residual stream activations taken from layer 3 of the
medium model.

| | |
|---|---|
| Features | 3,072 |
| Active per token (L0) | 21.1 |
| Residual variance explained | 76.8% |
| Dead features | 0 of 3,072 |

21 active features out of 3,072 is the number that matters. A dictionary that
fires on everything explains the variance but has learned nothing you can
read.

**The sparsity trade.** L1 is a choice, not a default, so it was swept rather
than guessed:

| L1 | L0 | Variance explained |
|---|---|---|
| 0.01 | 232.9 | 83.6% |
| 0.5 | 176.0 | 80.2% |
| 1.0 | 126.8 | 77.0% |
| 2.0 | 75.1 | 63.7% |
| 4.0 | 28.3 | 37.1% |
| 8.0 | 5.5 | negative |

The first sweep moved L0 by 15% across a 100× range of L1 and looked like a
bug. It was a scale problem: the useful range of the penalty depends on the
size of the activations, which depends on the layer and the model. Activations
are now rescaled to a mean norm of sqrt(d_model) before training and the
coefficient is stored with the autoencoder, so a value tuned here means the
same thing elsewhere.

## The feature browser

`browser/` is a static page that loads `features.json` and lines up, for each
feature, the held-out text it responded to most strongly, shaded by activation
at each token. Type a word to find the features that fire on it, or click any
word on the page. The page calls features "switches". The names on the first
tabs ("Places", "Feelings") were written by hand after reading the examples;
everything else is a number from the run.

```
python3 scripts/sae.py --run runs/medium --layer 3
python3 scripts/export_browser.py runs/medium
npx serve browser
```

To put it online, point any static host at `browser/`; on Vercel, set the root
directory to `browser`. Page motion is [Motion](https://motion.dev) (MIT, bundled).

Features above 8% density or below 0.01% are counted but not shown: a
direction that fires on almost everything, or almost nothing, tells you
little either way.

What it does not claim: these are replayed activations over a fixed slice of
held-out text, not live inference, and a feature that looks like one thing on
eight examples may be another on the ninth. Sparse autoencoders are a
hypothesis about how models store concepts, not a readout of what a model is
thinking.

## Running it

```
pip install torch numpy pyarrow tokenizers

python3 data/fetch.py                                   # TinyStories parquet
python3 scripts/prepare.py --parquet data/train-0.parquet
bash   scripts/scaling.sh 10000000                      # the three model sizes
python3 scripts/sae.py --run runs/medium --layer 3 --l1 2.5
python3 scripts/plot.py                                 # svg into docs/
python3 tests/test_nanoscope.py                         # 16 tests
```

## What is implemented here

- **Rotary position embeddings.** Each pair of channels in q and k is rotated
  by an angle that grows with position. Because attention compares them by dot
  product, rotating both leaves only the difference, so the model sees relative
  distance and nothing is added to the residual stream.
- **Grouped-query attention.** Queries keep all heads; keys and values use
  fewer and are shared across groups. The parameter saving is modest; the KV
  cache shrinking by the group factor is the reason it exists.
- **RMSNorm** without the mean subtraction, **SwiGLU** where one branch gates
  the other, pre-norm blocks so the residual stream stays a clean sum, and
  weight tying.
- **Training**: cosine schedule with warmup, gradient accumulation, gradient
  clipping, bf16 autocast on CUDA, checkpoint on best validation loss, and a
  JSONL log of loss and throughput per step.
- **The autoencoder**: unit-norm decoder columns with the gradient component
  along each direction removed before the step, a sparsity penalty weighted by
  decoder norm, dead-feature resampling, and an activation buffer that shuffles
  across sequences so a batch is not one example repeated.

## Tests

`python3 tests/test_nanoscope.py` — 16 tests, no framework needed.

They check behaviour rather than shapes: that rotary embeddings give the same
attention score at the same relative distance regardless of absolute position
and leave vector norms untouched; that changing a future token cannot change a
past logit; that grouped-query attention really shares its key and value
heads; that RMSNorm does not recentre; that a stronger L1 really does produce
sparser codes; and that the autoencoder beats predicting the mean.

One test exists because a test found it. An untrained model should cost
ln(vocab) nats per token, and this one did not — with a tied embedding, the
logit for the token already in the residual stream is inflated by roughly its
squared norm, so an untrained model looks far better than chance at copying
its input. The first few hundred steps of any run with tied weights should be
read with that in mind.

## Layout

```
nanoscope/      model, data, training loop, autoencoder, feature extraction
scripts/        prepare, train, sweep, sae, plot, export
browser/        the static feature browser
tests/          16 tests
docs/           generated plots and run summaries
```
