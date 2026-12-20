# English Wiki40B language models and MECO metrics

Four Transformer language models trained on English Wiki40B at four training-set sizes, and their word-level surprisal, Shannon entropy and Rényi entropy on the English MECO texts. They were produced with `scripts/train_lm_ucloud.ipynb` in the `multilingual-qp-hypothesis` repo, which also holds all the code mentioned below.

## Contents

```text
qp_lm_en/
├── README.md                     this file
├── en_merged.csv                 MECO English + new LM metrics, all four models  <- use this for the analysis
├── results/<size>.csv            the same rows, one file per model
├── models/<size>/checkpoint_best.pt
├── spm/unigram32k.model          SentencePiece tokenizer (needed to use the models)
├── dict/dict.txt                 fairseq dictionary, shared by all four models (needed to use the models)
└── train.log                     full training log (loss per epoch for every model)
```

`<size>` is the training-set size in tokens: `1000000`, `3162277`, `10000000`, `31622776` (10^6, 10^6.5, 10^7, 10^7.5).

For the reading-time analysis only `en_merged.csv` is needed. The models, tokenizer and dictionary are only needed to recompute the metrics (see the last section).

## `en_merged.csv`

The columns are the same as in `MECO/meco_merged/en_merged.csv`, so it can replace that file in the R scripts. The rows come from that file: reading times, frequency, length and the other non-LM columns are copied unchanged. Only these columns are new:

| Column | Meaning |
|---|---|
| `model` | training-set size label (`1000000`, `3162277`, `10000000`, `31622776`) |
| `model_size` | the exact number of training tokens of that model |
| `surp` | surprisal of the word, in bits |
| `shannon` | Shannon entropy of the next-token distribution, in bits |
| `renyi` | Rényi entropy with α = 0.5, in bits |
| `prev_*`, `prev2_*` | the same values for the previous word and the word before that, within one passage (`NA` at the start of a passage) |
| `taint` | always `none` |

Details:

- A word that is split into several sub-word tokens gets the **sum** of their surprisals. Its entropies are also the sum over its tokens.
- Each MECO passage is scored as one sequence, so the model sees all earlier words of the same passage as context.
- **Only these four sizes are included.** The original file has eight models (`-1` = full Wikipedia, and 10^6 to 10^9 tokens). Models of 10^8 tokens and above were not trained.
- **Row counts:** 2106 rows per model, but 2104 for `1000000`. The rows of each model are taken from the rows of the same model in the original file, and the original `1000000` rows already lack two words: sample 7 word 26 and sample 10 word 79. One more word, sample 4 word 33, is missing for every model. Missing words cannot be scored and are also absent from the context of the words after them.

**Sanity check.** Pearson correlation between the new surprisal and the surprisal of the same-sized model in the original file:

| Model | r |
|---|---|
| 1000000 | 0.926 |
| 3162277 | 0.920 |
| 10000000 | 0.901 |
| 31622776 | 0.913 |

## Using it with `scripts/xlang_analysis.Rmd`

- The Rmd reads `../MECO/meco_merged/<lang>_merged.csv`. Either replace `MECO/meco_merged/en_merged.csv` with this file (keep a copy of the original), or change the path for English.
- In `model_cross_val`, the four lines that compute `densities` are missing, so the function fails. Copy them back from `scripts/taint_analysis.Rmd`:

  ```r
  stdev = sigma(model)
  densities <- log(dnorm(testData[[d_var]],
                        mean=predict(model, newdata=testData),
                        sd=stdev))
  ```

- The target regression currently uses `renyi`. The `surp` variants are the commented-out lines next to it.

## How the models were trained

| Setting | Value |
|---|---|
| Data | English Wiki40B from Hugging Face (`google/wiki40b`), the first train shard (~1.1M paragraphs). Structural markers removed, one paragraph per line (`scripts/export_wiki40b_hf.py`). |
| Training sets | Paragraphs shuffled once (seed 0); each size takes the shortest prefix of that order that reaches its token count. The smaller training sets are therefore subsets of the larger ones. |
| Validation | the first 1M tokens of the Wiki40B validation split |
| Tokenizer | SentencePiece unigram, 32k vocabulary, trained on the training text. Pieces outside the vocabulary are mapped to `<unk>`. |
| Model | fairseq 0.12.2 `transformer_lm`: 6 layers, 512 dimensions, 8 heads, FFN 2048, shared input/output embeddings, context 512 tokens, dropout 0.1 |
| Optimisation | Adam (0.9, 0.98), lr 5e-4, inverse-sqrt schedule with 4000 warm-up updates, weight decay 0.01, ~32k tokens per update, fp16, seed 1 |
| Stopping | validation after every epoch; stop when the validation loss has not improved for 3 epochs; `checkpoint_best.pt` is the epoch with the lowest validation loss |
| Hardware | UCloud (DeiC Interactive HPC), 1/7 of an NVIDIA B200 (MIG 1g); Python 3.10, torch 2.8.0 (CUDA 12.8) |

All settings are in `scripts/train_lm.sh` and `scripts/prepare_lm_data.py`.

Each checkpoint is 467 MB because fairseq also stores the optimiser state in it. Only the model weights are used when computing metrics.

## Recomputing the metrics

Use this when you need a different Rényi α, first-token entropy instead of the sum, or another text.

Environment: Python 3.8–3.10, `fairseq==0.12.2`, `torch` (2.8.0 was used), `numpy<1.24`, `sentencepiece`. Install pip < 24.1 first, because newer pip refuses fairseq's dependencies. On a GPU machine the easiest route is `bash scripts/setup_env.sh` from the repo.

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # torch >= 2.6; harmless otherwise
python scripts/eval_surprisal.py \
  --checkpoint qp_lm_en/models/31622776/checkpoint_best.pt \
  --data-dir   qp_lm_en/dict \
  --spm-model  qp_lm_en/spm/unigram32k.model \
  --template   MECO/meco_merged/en_merged.csv \
  --model-label 31622776 \
  --model-size <model_size of this model in en_merged.csv> \
  --out 31622776.csv \
  --renyi-alpha 0.5          # optional; --entropy-agg first; --cpu (works, just slower)
```

The MECO words are read from `--template`: the script takes the template rows of the model named in `--model-label`, or of the first model in the file if there is none with that label. Its non-LM columns are copied to the output.
