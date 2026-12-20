"""Data preparation for the Wiki40B language models (called by train_lm.sh).

  train-tokenizer   fit the 32k Unigram LM tokenizer on <root>/raw/train.txt
  subsample         encode train/valid with that tokenizer, then write one
                    training file per token budget under <root>/data/<budget>/

Layout under <root>:
  raw/{train,valid}.txt          input, one paragraph per line
  raw/{train,valid}.spm          encoded (space-separated pieces)
  raw/train.counts.npy           tokens per training line
  spm/unigram32k.{model,vocab}   tokenizer
  data/<budget>/train.spm        subsampled training set
  data/<budget>/ntokens.txt      its actual token count (-> model_size column)
"""
import argparse
import os

import numpy as np
import sentencepiece as spm


def train_tokenizer(root):
    spm.SentencePieceTrainer.train(
        input=f"{root}/raw/train.txt", model_prefix=f"{root}/spm/unigram32k",
        vocab_size=32000, model_type="unigram",
        character_coverage=0.9995,  # SentencePiece default
        input_sentence_size=10_000_000, shuffle_input_sentence=True)


def encode(sp, src, dst, cap=0):
    """Stream-encode src to space-separated pieces; return per-line token counts."""
    counts, total = [], 0
    with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
        for line in fi:
            # Go through ids: out_type=str returns the raw text for out-of-vocabulary
            # pieces, which would put rare characters into the fairseq dictionary
            # (vocabulary > 32k). id_to_piece maps them to "<unk>" instead.
            pieces = [sp.id_to_piece(i) for i in sp.encode(line.rstrip("\n"))]
            if not pieces:
                continue
            fo.write(" ".join(pieces) + "\n")
            counts.append(len(pieces))
            total += len(pieces)
            if cap and total >= cap:
                break
    return np.array(counts, dtype=np.int64)


def subsample(root, budgets, valid_tokens):
    sp = spm.SentencePieceProcessor(model_file=f"{root}/spm/unigram32k.model")

    if not os.path.exists(f"{root}/raw/train.spm"):
        counts = encode(sp, f"{root}/raw/train.txt", f"{root}/raw/train.spm")
        np.save(f"{root}/raw/train.counts.npy", counts)
        encode(sp, f"{root}/raw/valid.txt", f"{root}/raw/valid.spm", valid_tokens)
    counts = np.load(f"{root}/raw/train.counts.npy")

    # Take the shortest prefix whose token count reaches the budget
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(counts))
    cum = np.cumsum(counts[perm])
    for b in budgets:
        d = f"{root}/data/{b}"
        os.makedirs(d, exist_ok=True)
        if b == "full":
            mask = np.ones(len(counts), bool)
            n = int(counts.sum())
        else:
            if cum[-1] < int(b):
                print(f"{b}: language has only {cum[-1]} tokens, skipping")
                continue
            k = int(np.searchsorted(cum, int(b))) + 1
            mask = np.zeros(len(counts), bool)
            mask[perm[:k]] = True
            n = int(cum[k - 1])
        with open(f"{root}/raw/train.spm", encoding="utf-8") as fi, \
                open(f"{d}/train.spm", "w", encoding="utf-8") as fo:
            for keep, line in zip(mask, fi):
                if keep:
                    fo.write(line)
        with open(f"{d}/ntokens.txt", "w") as f:
            f.write(str(n))
        print(f"{b}: {n} tokens")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train-tokenizer")
    t.add_argument("--root", required=True)

    s = sub.add_parser("subsample")
    s.add_argument("--root", required=True)
    s.add_argument("--budgets", nargs="+", required=True, help='token counts, or "full"')
    s.add_argument("--valid-tokens", type=int, default=0, help="cap on validation tokens (0 = no cap)")

    args = ap.parse_args()
    if args.cmd == "train-tokenizer":
        train_tokenizer(args.root)
    else:
        subsample(args.root, args.budgets, args.valid_tokens)


if __name__ == "__main__":
    main()
