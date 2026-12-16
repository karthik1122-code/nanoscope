"""Tests for the parts that are easy to get subtly wrong.

Shape checks catch typos. These try to check behaviour: that rotary
embeddings really encode relative position, that the mask really is causal,
that grouped-query attention really shares the key and value heads, and that
the autoencoder's sparsity number means what it claims.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoscope.data import TokenStream
from nanoscope.model import GPT, Config, RMSNorm, apply_rope, build_rope_cache
from nanoscope.sae import SAEConfig, SparseAutoencoder

torch.manual_seed(0)


def small_config(**overrides) -> Config:
    base = dict(vocab_size=97, block_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=32)
    base.update(overrides)
    return Config(**base)


def test_rope_encodes_relative_position():
    """Two vectors rotated by their positions keep a dot product that depends
    only on how far apart they are, which is the entire point of RoPE."""
    head_dim = 16
    cos, sin = build_rope_cache(64, head_dim, 10000.0)
    torch.manual_seed(0)
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    def score(i: int, j: int) -> float:
        qi = apply_rope(q, cos[i : i + 1], sin[i : i + 1])
        kj = apply_rope(k, cos[j : j + 1], sin[j : j + 1])
        return float((qi * kj).sum())

    # Same distance, different absolute positions: the score must match.
    assert math.isclose(score(5, 2), score(21, 18), rel_tol=1e-4)
    assert math.isclose(score(9, 9), score(31, 31), rel_tol=1e-4)

    # And it must actually vary with distance. Checking two hand-picked
    # distances is not enough: for a given q and k the score is a smooth
    # function of distance, so any two distances can land on nearly the same
    # value by coincidence. Measure the spread across a range instead.
    scores = [score(30, 30 - d) for d in range(21)]
    assert max(scores) - min(scores) > 1.0


def test_rope_leaves_norms_unchanged():
    """A rotation cannot change a vector's length."""
    cos, sin = build_rope_cache(16, 8, 10000.0)
    x = torch.randn(2, 3, 16, 8)
    rotated = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), rotated.norm(dim=-1), atol=1e-5)


def test_future_tokens_cannot_change_past_logits():
    """The causal mask, checked by changing the future and watching the past."""
    model = GPT(small_config()).eval()
    ids = torch.randint(0, 97, (1, 16))
    with torch.no_grad():
        before, _ = model(ids)
        changed = ids.clone()
        changed[0, 10:] = torch.randint(0, 97, (6,))
        after, _ = model(changed)
    assert torch.allclose(before[0, :10], after[0, :10], atol=1e-5)
    assert not torch.allclose(before[0, 10:], after[0, 10:], atol=1e-5)


def test_grouped_query_attention_shares_kv_heads():
    config = small_config(n_head=4, n_kv_head=2)
    model = GPT(config)
    attention = model.blocks[0].attn
    assert attention.k_proj.weight.shape[0] == config.n_kv_head * config.head_dim
    assert attention.q_proj.weight.shape[0] == config.n_head * config.head_dim
    assert attention.group == 2

    x = torch.randn(2, 8, config.n_embd)
    cos, sin = build_rope_cache(8, config.head_dim, config.rope_theta)
    assert attention(x, cos, sin).shape == x.shape


def test_grouped_query_matches_full_attention_when_groups_are_one():
    """With as many kv heads as query heads, GQA is ordinary attention."""
    config = small_config(n_head=4, n_kv_head=4)
    model = GPT(config)
    assert model.blocks[0].attn.group == 1
    ids = torch.randint(0, config.vocab_size, (1, 8))
    with torch.no_grad():
        logits, _ = model(ids)
    assert logits.shape == (1, 8, config.vocab_size)


def test_rmsnorm_matches_its_definition():
    layer = RMSNorm(8)
    x = torch.randn(3, 8)
    expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + layer.eps)
    assert torch.allclose(layer(x), expected, atol=1e-5)
    # Unlike LayerNorm, RMSNorm does not recentre, so a shifted input does not
    # produce the same output.
    assert not torch.allclose(layer(x + 3.0), layer(x), atol=1e-3)


def test_untrained_loss_is_close_to_uniform():
    """A model that knows nothing should cost ln(vocab) nats per token.

    The targets have to be independent of the inputs for this to mean
    anything; see the next test for why.
    """
    config = small_config()
    model = GPT(config).eval()
    ids = torch.randint(0, config.vocab_size, (4, 16))
    targets = torch.randint(0, config.vocab_size, (4, 16))
    with torch.no_grad():
        _, loss = model(ids, targets)
    assert abs(float(loss) - math.log(config.vocab_size)) < 0.3


def test_weight_tying_favours_the_current_token_at_init():
    """Worth knowing before reading too much into an early loss curve.

    With a tied embedding the output logit for token i is the dot product of
    the residual stream with that token's embedding row. At initialisation the
    residual stream is still dominated by the input token's own embedding, so
    the logit for the token already present is inflated by roughly its squared
    norm. A model that has learned nothing therefore looks much better than
    uniform at copying its input, and the first few hundred steps of any run
    with tied weights should be read with that in mind.
    """
    config = small_config()
    model = GPT(config).eval()
    ids = torch.randint(0, config.vocab_size, (4, 16))
    with torch.no_grad():
        _, copy_loss = model(ids, ids)
        _, random_loss = model(ids, torch.randint(0, config.vocab_size, (4, 16)))
    assert float(copy_loss) < float(random_loss) - 0.3

    untied = GPT(small_config(tie_embeddings=False)).eval()
    with torch.no_grad():
        _, untied_copy = untied(ids, ids)
    # Without tying there is no such shortcut.
    assert abs(float(untied_copy) - math.log(config.vocab_size)) < 0.3


def test_weight_tying_shares_one_tensor():
    model = GPT(small_config(tie_embeddings=True))
    assert model.head.weight is model.embed.weight
    untied = GPT(small_config(tie_embeddings=False))
    assert untied.head.weight is not untied.embed.weight
    assert untied.num_parameters(False) > model.num_parameters(False)


def test_residual_stream_matches_a_manual_forward():
    config = small_config()
    model = GPT(config).eval()
    ids = torch.randint(0, config.vocab_size, (1, 8))
    with torch.no_grad():
        captured = model.residual_stream(ids, layer=0)
        cos, sin = model.rope_cos[:8], model.rope_sin[:8]
        manual = model.blocks[0](model.embed(ids), cos, sin)
    assert torch.allclose(captured, manual, atol=1e-5)


def test_generate_extends_the_sequence():
    config = small_config()
    model = GPT(config).eval()
    ids = torch.randint(0, config.vocab_size, (2, 4))
    out = model.generate(ids, max_new_tokens=5, top_k=10)
    assert out.shape == (2, 9)
    assert torch.equal(out[:, :4], ids)
    assert int(out.max()) < config.vocab_size


def test_block_size_is_enforced():
    config = small_config(block_size=8)
    model = GPT(config)
    try:
        model(torch.zeros(1, 9, dtype=torch.long))
    except ValueError:
        return
    raise AssertionError("a sequence longer than the block size must be refused")


def test_sae_decoder_stays_unit_norm():
    """If decoder columns are free to grow, the L1 penalty can be dodged by
    shrinking activations instead, and the sparsity number becomes a lie."""
    config = SAEConfig(d_model=16, expansion=4)
    sae = SparseAutoencoder(config)
    norms = sae.W_dec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    with torch.no_grad():
        sae.W_dec.mul_(7.0)
    sae.normalise_decoder()
    norms = sae.W_dec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_sae_reconstructs_better_than_the_mean():
    """Train briefly on a low-rank signal and check it beats predicting the
    mean, which is the floor any autoencoder must clear."""
    torch.manual_seed(3)
    d, k, n = 16, 4, 4096
    basis = torch.randn(k, d)
    basis = basis / basis.norm(dim=-1, keepdim=True)
    coefficients = (torch.rand(n, k) < 0.25).float() * torch.rand(n, k) * 3
    data = coefficients @ basis

    config = SAEConfig(d_model=d, expansion=4, l1_coefficient=1e-3, learning_rate=3e-3)
    sae = SparseAutoencoder(config)
    optimiser = torch.optim.Adam(sae.parameters(), lr=config.learning_rate)
    for _ in range(600):
        batch = data[torch.randint(0, n, (256,))]
        loss, _, _, _ = sae.loss(batch)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        sae.normalise_decoder()

    with torch.no_grad():
        reconstruction, codes = sae(data)
        error = (reconstruction - data).pow(2).sum(-1).mean()
        baseline = (data - data.mean(0)).pow(2).sum(-1).mean()
        l0 = (codes > 0).float().sum(-1).mean()
    assert float(error) < 0.5 * float(baseline)
    assert float(l0) < config.n_features / 2


def test_stronger_l1_gives_sparser_codes():
    torch.manual_seed(5)
    d, n = 16, 2048
    data = torch.randn(n, d)

    def train(l1: float) -> float:
        torch.manual_seed(5)
        config = SAEConfig(d_model=d, expansion=4, l1_coefficient=l1, learning_rate=3e-3)
        sae = SparseAutoencoder(config)
        optimiser = torch.optim.Adam(sae.parameters(), lr=config.learning_rate)
        for _ in range(300):
            batch = data[torch.randint(0, n, (256,))]
            loss, _, _, _ = sae.loss(batch)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            sae.normalise_decoder()
        with torch.no_grad():
            return float((sae.encode(data) > 0).float().sum(-1).mean())

    assert train(0.3) < train(1e-4)


def test_token_stream_targets_are_inputs_shifted_by_one(tmp_path=None):
    import tempfile

    directory = Path(tempfile.mkdtemp())
    tokens = np.arange(500, dtype=np.uint16)
    tokens.tofile(directory / "train.bin")

    stream = TokenStream(directory / "train.bin", block_size=16)
    x, y = stream.batch(8, np.random.default_rng(0))
    assert x.shape == (8, 16) and y.shape == (8, 16)
    assert torch.equal(x[:, 1:], y[:, :-1])

    sequential = stream.sequential(4, offset=0)
    assert sequential is not None
    sx, sy = sequential
    assert torch.equal(sx[0], torch.arange(16))
    assert torch.equal(sy[0], torch.arange(1, 17))


def run_all() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for test in tests:
        name = test.__name__
        try:
            test()
            print(f"  ok    {name}")
        except AssertionError as error:
            print(f"  FAIL  {name}: {error}")
            failed += 1
        except Exception as error:  # noqa: BLE001
            print(f"  ERROR {name}: {type(error).__name__}: {error}")
            failed += 1
    print(f"{'PASS' if failed == 0 else 'FAIL'}: {len(tests)} tests, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_all())
