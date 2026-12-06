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

## Results: Qwen2.5-1.5B on an L4 ([`results/qwen1.5b`](results/qwen1.5b/summary.json))

Setup: 300 prompts (the first 48 tokens of WikiText-103 test paragraphs), 200 new tokens each, KGW with γ = 0.25 and a one-token context (h = 1). Qwen2.5-3B scores each continuation's perplexity. Detection rate is the share of watermarked texts flagged at a **1% false-positive rate**, with the threshold set from the 300 unwatermarked texts.

| scheme | oracle PPL (median) | repeated 4-grams | 25 tokens | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| none (sampling, T = 1) | 9.29 | 7.3% | – | – | – | – |
| KGW, δ = 1 | 10.79 | 6.2% | 23.0% | 43.7% | 66.0% | 89.0% |
| KGW, δ = 2 | 13.51 | 6.8% | 72.3% | 90.7% | 98.3% | 100.0% |
| KGW, δ = 4 | 38.11 | 10.2% | 99.3% | 100.0% | 100.0% | 100.0% |
| Unigram, δ = 2 | 16.15 | 8.4% | 63.3% | 87.7% | 88.3% | 98.0% |
| Gumbel | 2.65 | 55.3% | 96.3% | 98.0% | 99.3% | 99.7% |

**The detectors are calibrated.** On the unwatermarked texts, the share with p < 0.01 was between 0% and 1.3% for every scheme at every length, as it should be for 300 samples at a 1% level.

**KGW's δ trades quality for detectability.** δ = 2 is the useful setting: it catches 90.7% of texts after 50 tokens and every text after 200. The cost is a median perplexity of 13.5, against 9.3 without a watermark. δ = 4 detects 99.3% of texts after only 25 tokens, but its perplexity of 38.1 is four times the baseline. At δ = 1 the text barely changes, but 200 tokens are needed to catch 89%.

**Gumbel's low perplexity is a failure, not a win.** Each step of Gumbel sampling is exactly the model's distribution; the tests check that over independent contexts. But with h = 1 the keyed noise depends only on the previous token. Whenever the text revisits a token, the same noise picks the same successor, and the output falls into loops: **55.3% of its 4-grams are repeats**, against 7.3% for plain sampling. That repetitive text is what the oracle finds so predictable (median perplexity 2.65). Because detection scores each (context, token) pair only once, the loops add no evidence: the median z-score stops growing after 100 tokens (14.9 at 100, 14.9 at 200). A wider context h makes repeats rarer. Skipping the watermark on contexts already seen in the text removes them.

### Robustness

Detection at p < 0.01 on the 200-token texts after replacing a random fraction of the tokens with random tokens, and after a paraphrase by Qwen2.5-1.5B-Instruct (greedy):

| scheme | no attack (200 tokens) | 10% of tokens replaced | 20% | 30% | 50% | paraphrased |
|---|---|---|---|---|---|---|
| KGW, δ = 1 | 81.7% | 65.0% | 56.7% | 32.7% | 11.3% | 7.7% |
| KGW, δ = 2 | 100.0% | 99.3% | 96.0% | 90.0% | 44.3% | 26.3% |
| KGW, δ = 4 | 100.0% | 100.0% | 100.0% | 100.0% | 93.7% | 46.3% |
| Unigram, δ = 2 | 93.3% | 89.3% | 86.3% | 80.3% | 63.7% | 25.0% |
| Gumbel | 99.7% | 98.7% | 97.0% | 94.0% | 78.0% | 45.0% |

- **A random substitution breaks two scored pairs under KGW** (the token itself, and the context of the next one), but only one under Unigram. That is why Unigram, weaker on clean text, holds up better at 50% substitution: 63.7% against 44.3% for KGW at the same δ.
- **Paraphrasing is the real attack.** It removes most of the signal from every scheme, leaving 7.7% to 46.3% of texts detectable. The paraphrases are also shorter (median 52 to 95 tokens), which costs evidence too.

Generation took 70 to 85 s per scheme for 300 × 200 tokens with a hand-written KV-cache loop.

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
