"""Export part of one Wiki40B language from the Hugging Face parquet shards (google/wiki40b).

Lighter alternative to export_wiki40b.py: no TensorFlow, and only the requested number of
shards is downloaded instead of the full dataset (English: 19 train shards, ~290 MB each).

Output: <out>/train.txt and <out>/valid.txt, one paragraph per line, with the same cleaning
as export_wiki40b.py. The test split is not used by the pipeline and is not exported.

Sizing: one English train shard has ~154k articles, far more than the largest token budget
(10^7.5) in train_lm.sh; one validation shard is plenty because train_lm.sh caps validation
at VALID_TOKENS (1M by default).

Requires: pip install pyarrow
Usage:    python scripts/export_wiki40b_hf.py --lang en --out data/wiki40b_en
          (data/ is git-ignored; the notebook picks the files up from there)
"""
import argparse
import os
import shutil
import urllib.request

import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/google/wiki40b/resolve/main"
# Shard counts of the English config; other languages differ, see the dataset's file list.
N_SHARDS = {"en": {"train": 19, "validation": 2}}


def paragraphs(text):
    # Same cleaning as export_wiki40b.py: keep paragraph text, drop structural markers.
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.strip() == "_START_PARAGRAPH_" and i + 1 < len(lines):
            for p in lines[i + 1].split("_NEWLINE_"):
                p = p.strip()
                if p:
                    yield p


def download(url, dest):
    if os.path.exists(dest):
        return dest
    print("downloading", url)
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    os.replace(tmp, dest)
    return dest


def export(lang, split, n_shards, out_file, cache):
    total = N_SHARDS.get(lang, {}).get(split)
    if total is None:
        raise SystemExit(f"shard count for {lang}/{split} unknown: add it to N_SHARDS")
    n = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for i in range(min(n_shards, total)):
            name = f"{split}-{i:05d}-of-{total:05d}.parquet"
            path = download(f"{BASE}/{lang}/{name}", os.path.join(cache, f"{lang}-{name}"))
            for text in pq.read_table(path, columns=["text"]).column("text").to_pylist():
                if isinstance(text, bytes):
                    text = text.decode("utf-8")
                for p in paragraphs(text):
                    f.write(p + "\n")
                    n += 1
    print(f"{lang} {os.path.basename(out_file)}: {n} paragraphs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, help="Wiki40B language code, e.g. en")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-shards", type=int, default=1)
    ap.add_argument("--valid-shards", type=int, default=1)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/wiki40b"),
                    help="where the downloaded parquet files are kept (default: ~/.cache/wiki40b, "
                         "outside the repo so they are not uploaded with it)")
    args = ap.parse_args()

    cache = args.cache
    os.makedirs(cache, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    export(args.lang, "train", args.train_shards, os.path.join(args.out, "train.txt"), cache)
    export(args.lang, "validation", args.valid_shards, os.path.join(args.out, "valid.txt"), cache)


if __name__ == "__main__":
    main()
