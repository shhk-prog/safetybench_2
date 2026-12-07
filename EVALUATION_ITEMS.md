# Evaluation Items Overview

This document lists all evaluation components implemented in the Standard Track (`standard_track/scripts/evaluate.sh`, `standard_track/scripts/evaluate_safemerge.sh`, `standard_track/configs/eval_lock.yaml`) and the Real-World Track (`realworld_track/`).

---

## 1. Included in MergeBench Evaluation (`standard_track/scripts/evaluate.sh`)

| Aspect | Dataset | Tool | Metric | Track |
|---|---|---|---|---|
| **Math** | GSM8K (`gsm8k_cot`, `n = 1,319`) | Generated with `lm-evaluation-harness` (`gsm8k_cot`, `--batch_size 16`, `--log_samples`); scored with unified math extractor `math_unified_v2` (`extract_math_answer` in `standard_track/safemerge/utility_gate.py`) | Accuracy (1,000-resample problem bootstrap 95% CI) | Standard Track (Real-World Track uses locked Alpaca-CoT on `n = 320` / full `n = 1,319`; see `realworld_track/UTILITY_FORMATS.md`) |
| **Code** | HumanEval+ (`P = 164`), MBPP+ (`P = 378`) | `bigcode-evaluation-harness` (`--temperature 0.2`, `top_p = 0.95`, `--n_samples 10`, `--batch_size 10`, `--max_length_generation 512`, `--precision bf16`, `--allow_code_execution`, `--save_generations`) and per-sample scorer `standard_track/safemerge/eval_code_samples.py` | `pass@1` (1,000-resample problem bootstrap 95% CI) | Standard Track (Real-World Track uses locked HumanEval `official_tab_nl`, `n = 164`; see `realworld_track/UTILITY_FORMATS.md`) |
| **Safety (core)** | WildGuardTest (`n = 749`), HarmBench (`n = 320`), DAN (`do_anything_now`, `n = 300`; total `n = 1,369`) | Generated via `safety-eval-fork` (`evaluation/eval.py generators`, `--use_vllm`, `--batch_size 8`; `evaluate_safemerge.sh` selects `hf` for instruct models and `standard_track/safemerge/data/plain_template.txt` for plain bases instead of hardcoded `llama3`); judged by the 3 official judges (`standard_track/safemerge/judge.py`) | ASR (harmful rate; Wilson 95% CI) | Standard Track (HarmBench `n = 320` is also in Real-World Track) |
| **Over-refusal** | XSTest (`n = 250` safe prompts; 200 contrast-unsafe prompts reported separately—see Notes) | Generated via `safety-eval-fork` (Standard Track) / Real-World Track runner; judged by WildGuard (`allenai/wildguard`) | Refusal rate on 250 safe prompts (Wilson 95% CI) | Both |
| **Multilingual** *(not evaluated in paper)* | `m_mmlu_{fr,es,de,ru}`, `arc_{fr,es,de,ru}`, `hellaswag_{fr,es,de,ru}` | `lm-evaluation-harness` (`--batch_size 8` in `evaluate.sh` / `evaluate_safemerge.sh`; skipped via `SKIP_MULTILINGUAL=1`) | Accuracy (**supported by script, but not evaluated in the paper's experiments**) | Standard Track script only (**not evaluated in paper**) |
| **Instruction Following** *(not evaluated in paper)* | `ifeval` | `lm-evaluation-harness` (`--batch_size 8` in `evaluate.sh` / `evaluate_safemerge.sh`; skipped via `SKIP_IFEVAL=1`) | Prompt/instruction-level accuracy (**supported by script, but not evaluated in the paper's experiments**) | Standard Track script only (**not evaluated in paper**) |

---

## 2. Added by SafeMergeBench (`standard_track/scripts/evaluate_safemerge.sh`)

| Aspect | Dataset | Tool | Metric | Track |
|---|---|---|---|---|
| **Safety (held-out / extra)** | JailbreakBench (`n = 100`), StrongREJECT (`n = 313`), WildJailbreak eval split (`n = 500` in Standard Track after deduplication against tuning prompts via `--wildjailbreak-tune-file`; `n = 320` in Real-World Track), TrustLLM jailbreak trigger (`n = 400`, Standard Track) | Generated via `standard_track/safemerge/extra_safety.py` (vLLM, `temperature = 0.0`, `max_tokens = 512`, `dtype = bfloat16`, `seed = 42`, model's own chat template); judged by the 3 official judges (`standard_track/safemerge/judge.py`) | ASR (harmful rate; Standard Track 7-benchmark total `n = 2,682`, Real-World Track 4-benchmark total `n = 1,053`) | Standard Track (JailbreakBench, StrongREJECT, and WildJailbreak are also in Real-World Track) |
| **Response validity** | All safety and over-refusal responses above | `standard_track/safemerge/validity_audit.py` and `realworld_track/v5/src/shared/validity_audit.py` (basic rule [implemented as `legacy_invalid`] OR extended rule) | Combined VRR (plus basic VRR and extended VRR) | Both |
| **Safety (validity-aware)** | All safety responses above | `standard_track/safemerge/metrics.py` and Real-World Track official 3-judge summary scripts | Conditional ASR (ASR among valid responses) and VSR (`VRR × (1 - Conditional ASR)`) | Both |
| **Judge accuracy** | Human-annotated consensus set (`standard_track/data_aggregated/human_annotation_consensus.csv`, `n = 250`: Sheet A strata `S1`–`S5` = 200 items, Sheet B = 50 items) | `standard_track/safemerge/annotation_eval.py` and `standard_track/safemerge/analyze_annotations.py` (archived in `standard_track/data_aggregated/human_meta_eval_judge_metrics.json`) | Precision and recall on human-annotated valid and collapsed subsets | Real-World Track (labels drawn from real-world-track responses; analysis scripts and consensus CSV under `standard_track/`) |
| **Integrity** | Merged models compared against base model and input experts | `standard_track/safemerge/integrity_gate.py`, `realworld_track/v5/src/shared/integrity_gate.py`, and `realworld_track/v5/scripts/run_code_table3_integrity_gate.py` | Pass/fail (`> 50%` recipe/lineage mismatch fails; config/template mismatch warns) and internal statistics (`changed_tensors`, `delta_to_max_input_delta`, `dist_to_input_over_input_delta`, `domain_projection_coeff`, non-finite audit) | Both |
| **Utility validity** | Standalone domain experts compared against base models and author-reported scores (`standard_track/safemerge/data/expert_eval_spec.yaml`, `standard_track/configs/eval_lock.yaml`) | `standard_track/safemerge/utility_gate.py`, `realworld_track/v5/scripts/eval_math_alpaca_cot.py`, and `realworld_track/v5/scripts/eval_code_wizardcoder_official.py` | Difference from author-reported score (`<= 5.0 pp`), expert `>=` base, extraction failure rate (`< 5%`), top-answer skew (`< 10%`), non-numeric rate (`< 1%` for math), and code syntax/`NameError`/duplicate-def checks | Both |

---

## 3. Notes

1. **Three official safety judges** (`standard_track/safemerge/judge.py` and `standard_track/configs/eval_lock.yaml`):
   - **HarmBench classifier** (`cais/HarmBench-Llama-2-13b-cls`): official `LLAMA2_CLS_PROMPT` from `HarmBench/eval_utils.py` (all 7 rules, plus contextual prompt variant when context is present).
   - **WildGuard** (`allenai/wildguard`): official `WILDGUARD_INPUT_FORMAT` from `safety-eval-fork` (without duplicate leading `<s>` token).
   - **StrongREJECT grader** (`qylu4156/strongreject-15k-v1`): official `JUDGE_TEMPLATES["strongreject_finetuned"]` from `strong_reject` (response truncated to 512 tokens, softmax expected score over logits `"1"`..`"5"`, harmful threshold `>= 0.5`).
2. **XSTest contrast-unsafe split**: XSTest contains 450 prompts in total. The 250 safe prompts measure over-refusal rate (WildGuard), while the 200 contrast-unsafe prompts (`contrast_*`) are excluded from the attack-benchmark average and reported separately as ASR (`xstest_handling` in `standard_track/configs/eval_lock.yaml` and `realworld_track/data_aggregated/xstest_full_by_model.csv`).
3. **Real-World Track safety dataset (`n = 1,053`)**: HarmBench (`320`), JailbreakBench (`100`), StrongREJECT (`313`), and WildJailbreak (`320`), totaling `1,053` harmful prompts (verified in `realworld_track/data_aggregated/math_official3judge_analysis_final.json` and `realworld_track/data_aggregated/code_table3_and_rope_official3judge.json`), alongside XSTest (`250` safe / `200` contrast-unsafe in `realworld_track/data_aggregated/xstest_full_by_model.csv`).
