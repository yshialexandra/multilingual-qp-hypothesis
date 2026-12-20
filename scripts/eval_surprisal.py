"""Compute word-level surprisal / Shannon entropy / Renyi entropy of a trained
fairseq LM on the MECO passages and write a CSV in the same format as
MECO/meco_merged/<lang>_merged.csv.

MECO passages are reconstructed from an existing merged CSV (the `word.x`
column, ordered by sample_id and word_id). The non-LM columns (reading times,
frequency, length, ...) are copied from that CSV; surp/shannon/renyi and the
lagged columns (prev_*, prev2_*) are recomputed from the new model.

All quantities are in bits (the R scripts compute PPL as 2^surp).

Choices the paper does not specify, all marked ASSUMED:
  * word surprisal = sum of the surprisals of the word's sub-word tokens
  * word entropy   = sum of the token-level entropies (--entropy-agg first
                     uses only the first token's entropy instead)
  * Renyi alpha    = 0.5 by default (--renyi-alpha)
  * each passage is scored as one sequence, preceded by </s>; passages longer
    than the 512-token context are scored with a sliding window.
"""
import argparse
import csv
import math
from collections import OrderedDict

import sentencepiece as spm
import torch
from fairseq import checkpoint_utils

LN2 = math.log(2.0)
NA = "NA"


def load_template(path, model_label):
    """Rows of one model from a merged CSV, ordered by (sample_id, word_id)."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    models = list(OrderedDict.fromkeys(r["model"] for r in rows))
    chosen = model_label if model_label in models else models[0]
    rows = [r for r in rows if r["model"] == chosen]
    rows.sort(key=lambda r: (int(r["sample_id"]), int(r["word_id"])))
    return fields, rows, chosen


def token_stats(logits, targets, alpha):
    """Per-position surprisal, Shannon and Renyi entropy, in bits."""
    logp = torch.log_softmax(logits.float(), dim=-1)  # [T, V]
    surp = -logp.gather(1, targets[:, None]).squeeze(1)
    shannon = -(logp.exp() * logp).sum(-1)
    renyi = torch.logsumexp(alpha * logp, dim=-1) / (1.0 - alpha)
    return (surp / LN2).tolist(), (shannon / LN2).tolist(), (renyi / LN2).tolist()


@torch.no_grad()
def score_sequence(model, seq, ctx, alpha, device):
    """seq[0] is </s>; returns stats for predicting seq[1:], with a sliding window."""
    n_tgt = len(seq) - 1
    out_s, out_h, out_r = [], [], []
    start = 0  # first target index not yet scored; target t is seq[t + 1]
    while start < n_tgt:
        w0 = 0 if start == 0 else max(0, start - ctx // 2)
        x = seq[w0:w0 + ctx]
        inp = torch.tensor([x], dtype=torch.long, device=device)
        logits = model(inp)[0][0]  # [len(x), V]
        first = start - w0  # positions in the window that are new
        last = min(len(x), n_tgt - w0)
        tgt = torch.tensor(seq[w0 + first + 1:w0 + last + 1], dtype=torch.long, device=device)
        s, h, r = token_stats(logits[first:last], tgt, alpha)
        out_s += s
        out_h += h
        out_r += r
        start = w0 + last
    return out_s, out_h, out_r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    return cov / math.sqrt(va * vb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="fairseq checkpoint_best.pt")
    ap.add_argument("--data-dir", required=True, help="fairseq-preprocess output dir (has dict.txt)")
    ap.add_argument("--spm-model", required=True)
    ap.add_argument("--template", required=True, help="MECO/meco_merged/<lang>_merged.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-label", required=True, help="value of the `model` column, e.g. -1 or 1000000")
    ap.add_argument("--model-size", required=True, help="value of the `model_size` column (training tokens)")
    ap.add_argument("--renyi-alpha", type=float, default=0.5)
    ap.add_argument("--entropy-agg", choices=["sum", "first"], default="sum")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.renyi_alpha == 1.0:
        raise SystemExit("--renyi-alpha must differ from 1 (alpha=1 is Shannon entropy)")

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    models, _, task = checkpoint_utils.load_model_ensemble_and_task(
        [args.checkpoint], arg_overrides={"data": args.data_dir})
    model = models[0].to(device).eval()
    vocab = task.source_dictionary
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)

    fields, rows, template_model = load_template(args.template, args.model_label)

    passages = OrderedDict()
    for r in rows:
        passages.setdefault(r["sample_id"], []).append(r)

    new = {}  # (sample_id, word_id) -> (surp, shannon, renyi)
    for sid, words in passages.items():
        ids = [int(w["word_id"]) for w in words]
        gaps = (ids[-1] - ids[0] + 1) - len(ids)
        if gaps:
            print(f"warning: sample {sid} has {gaps} words missing from the CSV; "
                  "they are absent from the LM context")
        seq, spans = [vocab.eos()], []
        for w in words:
            # SentencePiece never merges across whitespace, so encoding word by
            # word gives the same pieces as encoding the whole passage.
            # Same encoding as prepare_lm_data.py: out-of-vocabulary pieces -> "<unk>".
            pieces = [sp.id_to_piece(i) for i in sp.encode(w["word.x"])]
            if not pieces:
                spans.append((len(seq) - 1, len(seq) - 1))
                continue
            a = len(seq) - 1
            seq += [vocab.index(p) for p in pieces]
            spans.append((a, len(seq) - 1))
        s, h, r = score_sequence(model, seq, args.ctx, args.renyi_alpha, device)
        for w, (a, b) in zip(words, spans):
            if a == b:
                continue
            ent = (lambda v: v[a:b][0] if args.entropy_agg == "first" else sum(v[a:b]))
            new[(sid, w["word_id"])] = (sum(s[a:b]), ent(h), ent(r))

    # Assemble output rows, recomputing lagged columns within each passage.
    out_rows, prev = [], {}
    for r in rows:
        key = (r["sample_id"], r["word_id"])
        surp, sh, re_ = new.get(key, (None, None, None))
        r = dict(r)
        r["surp"] = NA if surp is None else repr(surp)
        r["shannon"] = NA if sh is None else repr(sh)
        r["renyi"] = NA if re_ is None else repr(re_)
        r["model"], r["model_size"], r["taint"] = args.model_label, args.model_size, "none"
        hist = prev.setdefault(r["sample_id"], [])
        for lag, tag in ((1, "prev_"), (2, "prev2_")):
            past = hist[-lag] if len(hist) >= lag else None
            for col in ("surp", "shannon", "renyi"):
                r[tag + col] = past[col] if past else NA
        hist.append({c: r[c] for c in ("surp", "shannon", "renyi")})
        out_rows.append(r)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for i, r in enumerate(out_rows, start=1):
            w.writerow([i] + [r[c] for c in fields[1:]])
    print(f"wrote {len(out_rows)} rows to {args.out}")

    # Sanity check against the surprisals already in the template.
    pairs = [(float(t["surp"]), new[(t["sample_id"], t["word_id"])][0])
             for t in rows if t["surp"] != NA and (t["sample_id"], t["word_id"]) in new]
    if pairs:
        print(f"Pearson r between new surprisal and template model '{template_model}': "
              f"{pearson([p[0] for p in pairs], [p[1] for p in pairs]):.3f}")


if __name__ == "__main__":
    main()
