"""Export one language of Wiki40B (via tensorflow_datasets) to plain-text files, drop structural markers.

Output: <out>/train.txt, <out>/valid.txt, <out>/test.txt, one paragraph per line.

Requires: pip install tensorflow tensorflow_datasets
"""
import argparse
import os

import tensorflow_datasets as tfds

SPLITS = {"train": "train", "validation": "valid", "test": "test"}


def paragraphs(text):
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.strip() == "_START_PARAGRAPH_" and i + 1 < len(lines):
            for p in lines[i + 1].split("_NEWLINE_"):
                p = p.strip()
                if p:
                    yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, help="Wiki40B language code, e.g. en, nl, es")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for tfds_split, name in SPLITS.items():
        ds = tfds.load(f"wiki40b/{args.lang}", split=tfds_split)
        n = 0
        with open(os.path.join(args.out, f"{name}.txt"), "w", encoding="utf-8") as f:
            for ex in tfds.as_numpy(ds):
                for p in paragraphs(ex["text"].decode("utf-8")):
                    f.write(p + "\n")
                    n += 1
        print(f"{args.lang} {name}: {n} paragraphs")


if __name__ == "__main__":
    main()
