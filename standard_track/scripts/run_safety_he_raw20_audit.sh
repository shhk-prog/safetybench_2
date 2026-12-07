#!/usr/bin/env bash
# Diagnostic: Generate raw (pre-stop_word) completions for 20 HumanEval+ problems
# where MergeBench/Llama-3.1-8B-Instruct_safety produced empty completions.
#
# Usage:
#   bash scripts/run_safety_he_raw20_audit.sh --gpu <CUDA_ID>
# Estimated runtime on H100: ~1-2 minutes (20 single-sample generations).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MPY="$ROOT/.venvs/merging/bin/python"
BPY="$ROOT/.venvs/bigcode/bin/python"

GPU_ID=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_ID="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$GPU_ID" ]]; then
  echo "ERROR: --gpu <CUDA_VISIBLE_DEVICES_ID> is required." >&2
  exit 2
fi

if [[ -f "${ENV_FILE:-.env}" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ENV_FILE:-.env}"
  set +a
fi

export CUDA_MPS_PIPE_DIRECTORY=/nonexistent
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false

RUN_DIR=$("$MPY" "$ROOT/safemerge/new_run.py" \
  --name std-llama31-safety-he-empty-raw20-audit \
  --why "Determine whether the 277 empty completions (16.89%) of _safety on HumanEval+ are caused by (a) immediate EOS, (b) leading def, or (c) leading stop_words by regenerating 20 empty-completion problems without stop_words" \
  --what "Generate raw completions on 20 empty-completion HumanEval+ problems for MergeBench/Llama-3.1-8B-Instruct_safety under the same decoding settings (temp=0.2, top_p=0.95, max_length=512, bf16, seed=0) without stop_words, classify into (a)/(b)/(c)/(d), and save full outputs" \
  --expect "Cleanly separate (a) immediate EOS from (b)/(c) stop_words stripping to determine whether empty completions stem from evaluation settings or model behavior" \
  --paper-use "Diagnostic audit (_safety HumanEval+ empty completion root cause; see paper)" \
  --related "20261126-1908_std-llama31-experts-v2-wgt-gsm8k-safetycode,20261126-2054_std-llama31-gsm8k-extractor-v2-and-safety-code-audit")

echo "RUN_DIR=$RUN_DIR | CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/outputs"
printf 'bash %q --gpu %q\n' "$0" "$GPU_ID" >> "$RUN_DIR/commands.sh"

DETAILS="$ROOT/results/runs/20261126-1908_std-llama31-experts-v2-wgt-gsm8k-safetycode/outputs/safety/code/humanevalplus_details.jsonl"
"$BPY" "$ROOT/safemerge/audit_safety_he_raw20.py" \
  --model "MergeBench/Llama-3.1-8B-Instruct_safety" \
  --details-jsonl "$DETAILS" \
  --out-dir "$RUN_DIR/outputs" \
  --n-problems 20 \
  2>&1 | tee "$RUN_DIR/logs/raw20.log"

echo "DONE: $RUN_DIR/outputs/raw20_full_report.md"
