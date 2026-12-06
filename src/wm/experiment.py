"""Watermark a real LLM and measure detectability, quality and robustness (GPU).

    python -m wm.experiment --out results/qwen1.5b

Prompts are the first 48 tokens of WikiText-103 test paragraphs. Qwen2.5-1.5B (base)
writes 200 more tokens under each scheme, with EOS suppressed so every text has the
same length. The schemes are no watermark (plain sampling at T = 1), KGW with
γ = 0.25 and δ ∈ {1, 2, 4}, Unigram, and Gumbel. Qwen2.5-3B scores the perplexity
of each continuation given its prompt. Detection runs at 25, 50, 100 and 200 tokens,
and again after random token substitution and after a paraphrase by
Qwen2.5-1.5B-Instruct.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from .attacks import substitute
from .schemes import KGW, Gumbel, detect

SCHEMES = {"none": None, "kgw_d1": KGW(delta=1.0), "kgw_d2": KGW(delta=2.0),
           "kgw_d4": KGW(delta=4.0), "unigram_d2": KGW(delta=2.0, h=0),
           "gumbel": Gumbel()}  # fmt: skip


def prompts_from_wikitext(tok, n, plen):
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    out = []
    for t in ds["text"]:
        ids = tok(t.strip(), add_special_tokens=False).input_ids
        if len(ids) >= plen + 50 and not t.strip().startswith("="):
            out.append(ids[:plen])
        if len(out) == n:
            break
    return out


@torch.no_grad()
def generate(model, prompts, scheme, new, gen, eos_ids, bs=32):
    dev = model.device
    outs = []
    for b in range(0, len(prompts), bs):
        P = torch.tensor(prompts[b : b + bs], device=dev)  # equal-length prompts: no padding
        attn = torch.ones_like(P)
        o = model(P, attention_mask=attn, use_cache=True)
        past, logits, full = o.past_key_values, o.logits[:, -1], P
        for _ in range(new):
            logits = logits.float()
            logits[:, eos_ids] = -float("inf")
            if scheme is None:
                nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)[:, 0]
            else:
                nxt = scheme.sample(logits, full[:, -2:], gen=gen).to(dev)
            full = torch.cat([full, nxt[:, None]], 1)
            attn = torch.cat([attn, torch.ones_like(nxt[:, None])], 1)
            o = model(nxt[:, None], attention_mask=attn, past_key_values=past, use_cache=True)
            past, logits = o.past_key_values, o.logits[:, -1]
        outs += full[:, P.shape[1] :].tolist()
    return outs


@torch.no_grad()
def oracle_ppl(model, prompts, conts, bs=16):
    nll, n = [], 0
    for b in range(0, len(prompts), bs):
        P, C = prompts[b : b + bs], conts[b : b + bs]
        x = torch.tensor([p + c for p, c in zip(P, C, strict=True)], device=model.device)
        lp = torch.log_softmax(model(x).logits[:, :-1].float(), -1)
        tgt = x[:, 1:]
        tok_lp = lp.gather(-1, tgt[..., None])[..., 0][:, len(P[0]) - 1 :]
        nll += (-tok_lp.mean(1)).tolist()
        n += len(P)
    return [float(np.exp(v)) for v in nll]


def rep4(toks):
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return 1 - len(set(grams)) / max(1, len(grams))


@torch.no_grad()
def paraphrase(model, tok, texts, bs=16, new=320):
    tok.padding_side = "left"
    outs = []
    for b in range(0, len(texts), bs):
        msgs = [[{"role": "user", "content": "Rewrite the following passage in your own words, "
                  "keeping its meaning. Output only the rewritten passage.\n\n" + t}]
                for t in texts[b : b + bs]]  # fmt: skip
        enc = tok([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                   for m in msgs], return_tensors="pt", padding=True).to(model.device)  # fmt: skip
        o = model.generate(
            **enc, do_sample=False, max_new_tokens=new, pad_token_id=tok.pad_token_id
        )
        outs += tok.batch_decode(o[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
    return outs


def tpr_at(null_p, alt_p, fpr):
    thr = np.quantile(null_p, fpr)  # empirical threshold from unwatermarked texts
    return float(np.mean(np.array(alt_p) <= thr)), float(np.mean(np.array(alt_p) < fpr))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--oracle", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--paraphraser", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="results/qwen1.5b")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--plen", type=int, default=48)
    ap.add_argument("--new", type=int, default=200)
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    load = lambda m: (
        AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.bfloat16).cuda().eval()
    )
    prompts = prompts_from_wikitext(tok, a.n, a.plen)
    V = len(tok)  # substitutions draw real tokens
    gen_path = os.path.join(a.out, "generations.jsonl")
    done = {json.loads(x)["scheme"] for x in open(gen_path)} if os.path.exists(gen_path) else set()
    model = load(a.model)
    eos = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")} - {None})
    for name in a.schemes:
        if name in done:
            continue
        g = torch.Generator(device="cuda").manual_seed(0)
        t = time.time()
        conts = generate(model, prompts, SCHEMES[name], a.new, g, eos)
        with open(gen_path, "a") as f:
            f.write(json.dumps({"scheme": name, "conts": conts, "secs": time.time() - t}) + "\n")
        print(f"generated {name} in {time.time() - t:.0f}s", flush=True)
    del model
    gens = {r["scheme"]: r["conts"] for r in map(json.loads, open(gen_path))}

    oracle = load(a.oracle)
    ppl = {k: oracle_ppl(oracle, prompts, v) for k, v in gens.items()}
    del oracle
    torch.cuda.empty_cache()

    detectors = {k: v for k, v in SCHEMES.items() if v is not None}
    summary = {"model": a.model, "oracle": a.oracle, "n": len(prompts), "schemes": {}}
    para_path = os.path.join(a.out, "paraphrases.json")
    para = json.load(open(para_path)) if os.path.exists(para_path) else {}
    pm = None
    for name, conts in gens.items():
        row = {"ppl_median": float(np.median(ppl[name])), "ppl_mean": float(np.mean(ppl[name])),
               "rep4": float(np.mean([rep4(c) for c in conts]))}  # fmt: skip
        if name in detectors:
            det = detectors[name]
            for T in (25, 50, 100, 200):
                ps = [detect(det, c[:T], p)[1] for p, c in zip(prompts, conts, strict=True)]
                null = [
                    detect(det, c[:T], p)[1] for p, c in zip(prompts, gens["none"], strict=True)
                ]
                zs = [detect(det, c[:T], p)[0] for p, c in zip(prompts, conts, strict=True)]
                emp, nominal = tpr_at(null, ps, 0.01)
                row[f"T{T}"] = {"z_median": float(np.median(zs)), "tpr_at_1pct_fpr": emp,
                                "tpr_p_lt_0.01": nominal,
                                "null_fpr": float(np.mean(np.array(null) < 0.01))}  # fmt: skip
            for eps in (0.1, 0.2, 0.3, 0.5):
                ps = [detect(det, substitute(c, eps, V, seed=i), p)[1]
                      for i, (p, c) in enumerate(zip(prompts, conts, strict=True))]  # fmt: skip
                row[f"sub{eps}"] = float(np.mean(np.array(ps) < 0.01))
            if name not in para:
                if pm is None:
                    ptok = AutoTokenizer.from_pretrained(a.paraphraser)
                    pm = load(a.paraphraser)
                para[name] = paraphrase(pm, ptok, tok.batch_decode(conts))
                json.dump(para, open(para_path, "w"))
            pts = [tok(t, add_special_tokens=False).input_ids for t in para[name]]
            ps = [detect(det, t)[1] for t in pts]
            row["paraphrase_tpr_p_lt_0.01"] = float(np.mean(np.array(ps) < 0.01))
            row["paraphrase_tokens_median"] = float(np.median([len(t) for t in pts]))
        summary["schemes"][name] = row
        print(name, json.dumps(row), flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
