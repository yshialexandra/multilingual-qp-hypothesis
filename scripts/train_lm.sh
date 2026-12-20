#!/usr/bin/env bash
# Train the Wiki40B language models with fairseq and compute their word-level surprisals on MECO.
#
# Usage:  scripts/train_lm.sh <meco-lang-code> [prepare|train|eval|all]
#   e.g.  scripts/train_lm.sh en all
#
# Stages
#   prepare  export Wiki40B, fit the Unigram tokenizer, subsample, fairseq-preprocess
#   train    one fairseq-train run per training-set size
#   eval     per-word surprisal/entropy on MECO -> work/<lang>/<lang>_merged.csv
#
# Requires: tensorflow, tensorflow_datasets, sentencepiece, numpy, torch, fairseq.
# Everything marked ASSUMED is not specified in the paper.
set -euo pipefail

LANG_CODE=${1:?usage: $0 <meco-lang-code> [prepare|train|eval|all]}
STAGE=${2:-all}

# MECO language code -> Wiki40B language code
declare -A WIKI=( [du]=nl [ee]=et [en]=en [fi]=fi [ge]=de [gr]=el [he]=he
                  [it]=it [ko]=ko [no]=no [ru]=ru [sp]=es [tr]=tr )
W=${WIKI[$LANG_CODE]:?unknown MECO language code: $LANG_CODE}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
WORK=${WORK:-$PWD/work}
ROOT=$WORK/$LANG_CODE
CKPT_ROOT=${CKPT_ROOT:-$PWD/checkpoints}/$LANG_CODE
TEMPLATE=${TEMPLATE:-$REPO/MECO/meco_merged/${LANG_CODE}_merged.csv}

# Training-set sizes in tokens.(10^6, 10^6.5, 10^7, 10^7.5)
BUDGETS=(1000000 3162277 10000000 31622776)

VALID_TOKENS=${VALID_TOKENS:-1000000}
MAX_TOKENS=${MAX_TOKENS:-2048}
UPDATE_FREQ=${UPDATE_FREQ:-16}
SEED=${SEED:-1}
WORKERS=${WORKERS:-16}

# torch >= 2.6 loads checkpoints with weights_only=True by default. fairseq 0.12.2 checkpoints
# loaded fine that way in a test with torch 2.8 (resume + eval), but anything non-tensor in a
# checkpoint would be rejected; this restores the old behaviour as a safeguard.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

mkdir -p "$ROOT/raw" "$ROOT/spm" "$ROOT/data"

prepare() {
  # --- 1. Wiki40B -> plain text, one paragraph per line ---
  if [[ ! -s $ROOT/raw/train.txt ]]; then
    python "$HERE/export_wiki40b.py" --lang "$W" --out "$ROOT/raw"
  fi

  # --- 2. Unigram LM tokenizer, 32k vocab, fitted on the full training split ---
  if [[ ! -s $ROOT/spm/unigram32k.model ]]; then
    python "$HERE/prepare_lm_data.py" train-tokenizer --root "$ROOT"
  fi

  # --- 3. Encode, then subsample whole lines until each token budget is reached ---
  python "$HERE/prepare_lm_data.py" subsample --root "$ROOT" \
      --budgets "${BUDGETS[@]}" --valid-tokens "$VALID_TOKENS"

  # --- 4. fairseq-preprocess; every size reuses one dictionary ---
  # BUDGETS has no "full" entry, so the dictionary is built from the largest budget
  # (processed first, hence the descending loop) and reused by the smaller ones.
  local dict=""
  for ((i=${#BUDGETS[@]}-1; i>=0; i--)); do
    local B=${BUDGETS[i]}
    [[ -s $ROOT/data/$B/train.spm ]] || continue
    local args=(--only-source --workers "$WORKERS"
                --trainpref "$ROOT/data/$B/train.spm"
                --validpref "$ROOT/raw/valid.spm"
                --destdir "$ROOT/data/$B/bin")
    [[ -z $dict ]] || args+=(--srcdict "$dict")
    # Rebuild from scratch: fairseq-preprocess refuses to overwrite an existing dict.txt,
    # and a stale bin/ would not match the train.spm just written by subsample.
    rm -rf "$ROOT/data/$B/bin"
    fairseq-preprocess "${args[@]}"
    [[ -n $dict ]] || dict=$ROOT/data/$B/bin/dict.txt
  done
}

train() {
  for B in "${BUDGETS[@]}"; do
    [[ -d $ROOT/data/$B/bin ]] || continue
    # A run counts as finished only when the DONE marker exists. checkpoint_best.pt
    # alone does not mean that: it already exists after the first epoch, so a job
    # killed by a time limit would otherwise be skipped as "trained". If the run was
    # interrupted, fairseq-train resumes from checkpoint_last.pt in --save-dir
    # (model, optimizer, lr schedule and early-stopping counter).
    [[ -e $CKPT_ROOT/$B/DONE ]] && { echo "skip $B (already trained)"; continue; }
    [[ -e $CKPT_ROOT/$B/checkpoint_last.pt ]] && echo "resuming $B from checkpoint_last.pt"
    # NOTE on warm-up: with --max-tokens*--update-freq = ~32k tokens/update, a
    # 1M-token corpus gives ~30 updates per epoch, so the 4000-update warm-up
    # spans >100 epochs. Lower UPDATE_FREQ for the smallest sizes if early
    # stopping (patience 3) fires before the warm-up ends.
    local args=(
      --task language_modeling
      --arch transformer_lm                  # fairseq default: 6 layers, 512 dim, 8 heads, FFN 2048
      --share-decoder-input-output-embed     # paper: shared input-output embeddings
      --tokens-per-sample 512                # paper: context window 512
      --sample-break-mode none
      --dropout 0.1                          # paper
      --optimizer adam
      --adam-betas '(0.9, 0.98)'             # ASSUMED: fairseq LM example
      --weight-decay 0.01                    # ASSUMED: fairseq LM example
      --clip-norm 0.0                        # ASSUMED: fairseq LM example
      --lr 5e-4                              # paper
      --lr-scheduler inverse_sqrt            # ASSUMED: fairseq LM example
      --warmup-updates 4000                  # paper
      --warmup-init-lr 1e-07                 # ASSUMED: fairseq LM example
      --max-tokens "$MAX_TOKENS"
      --update-freq "$UPDATE_FREQ"
      --fp16
      --max-epoch 1000                       # effectively unbounded; early stopping ends the run
      --validate-interval 1                  # paper: evaluate after each full epoch
      --patience 3                           # paper: early stopping, patience 3
      --best-checkpoint-metric loss
      --no-epoch-checkpoints
      --save-dir "$CKPT_ROOT/$B"
      --seed "$SEED"
    )
    fairseq-train "$ROOT/data/$B/bin" "${args[@]}"
    touch "$CKPT_ROOT/$B/DONE"   # only reached if fairseq-train exited successfully (set -e)
  done
}

evaluate() {
  mkdir -p "$ROOT/results"
  local outs=()
  for B in "${BUDGETS[@]}"; do
    [[ -e $CKPT_ROOT/$B/DONE ]] || { echo "skip $B (training not finished)"; continue; }
    local label=$B size
    [[ $B == full ]] && label=-1
    size=$(cat "$ROOT/data/$B/ntokens.txt")
    python "$HERE/eval_surprisal.py" \
      --checkpoint "$CKPT_ROOT/$B/checkpoint_best.pt" \
      --data-dir "$ROOT/data/$B/bin" \
      --spm-model "$ROOT/spm/unigram32k.model" \
      --template "$TEMPLATE" \
      --model-label "$label" --model-size "$size" \
      --out "$ROOT/results/$B.csv"
    outs+=("$ROOT/results/$B.csv")
  done
  # Stack the per-model CSVs (identical headers) into one file for the R scripts.
  local merged=$ROOT/${LANG_CODE}_merged.csv
  head -n 1 "${outs[0]}" > "$merged"
  for f in "${outs[@]}"; do tail -n +2 "$f" >> "$merged"; done
  echo "wrote $merged"
}

case $STAGE in
  prepare) prepare ;;
  train)   train ;;
  eval)    evaluate ;;
  all)     prepare; train; evaluate ;;
  *)       echo "unknown stage: $STAGE" >&2; exit 1 ;;
esac
