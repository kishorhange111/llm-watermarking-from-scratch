# llm-watermarking-from-scratch

[![CI](https://github.com/kishorhange111/llm-watermarking-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorhange111/llm-watermarking-from-scratch/actions/workflows/ci.yml)

This repo watermarks LLM output and detects it from the text alone, using only a secret key. It builds two schemes from scratch, adds statistically calibrated detectors, attacks the watermark, and runs a study on Qwen2.5.

## Keyed randomness ([`prf.py`](src/wm/prf.py))

Each step needs one uniform number per vocabulary entry, determined by the key, the previous h tokens and the candidate token. The detector must regenerate exactly the same numbers. They come from the SplitMix64 finaliser, written in int64 torch: the multiplications wrap mod 2⁶⁴, and the shifts are made logical by masking. That is bit-identical to a pure-Python reference on CPU and on GPU, and vectorised over a 152k vocabulary.

## Schemes ([`schemes.py`](src/wm/schemes.py))

| | KGW (Kirchenbauer et al. 2023) | Gumbel (Aaronson 2022) |
|---|---|---|
| generation | add δ to a keyed "green" γ-fraction of the vocabulary | emit argmax_v r_v^(1/p_v), with r from the key |
| output distribution | **shifted** toward green tokens | **exactly the model's** (the Gumbel-max trick with keyed noise) |
| per-token evidence | 1 if the token is green | −log(1 − r_token) |
| null distribution | Binomial(T, γ), so z = (G − γT)/√(Tγ(1−γ)) | Gamma(T, 1) |
| weakness | changes the text; little signal on low-entropy steps | deterministic: the same prompt gives the same text |

Unigram (Zhao et al. 2023) is KGW with a single fixed green list (h = 0).

Detection scores each (context, token) pair once. Repeated n-grams are not independent evidence, and counting them breaks the null distribution.

## Tests

`pytest -q` runs 13 CPU tests. They check:
- the PRF matches the reference bit for bit, passes a KS test for uniformity, and its pointwise form equals the full vector;
- green lists have fraction γ;
- **p-values on unwatermarked text are uniform** (KS test) for KGW with h = 1 and h = 2 and for Gumbel;
- watermarked text is detected at p < 10⁻⁶, and a wrong key sees nothing;
- **Gumbel sampling is distortion-free**: over 40,000 independent contexts, the chosen tokens pass a χ² test against p;
- KGW's green rate under δ = 2 matches the closed form γe^δ / (γe^δ + 1 − γ);
- low-entropy text carries little KGW signal;
- deduplication removes repeated pairs;
- the evidence falls monotonically as more tokens are substituted.

```
pip install -e ".[dev]" && pytest -q
pip install -e ".[gpu]" && python -m wm.experiment --out results/qwen1.5b
```
