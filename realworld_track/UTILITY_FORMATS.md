# Real-World Track Utility Evaluation Formats

This document records the single-expert utility evaluation formats, verification criteria, verbatim prompt templates, generation settings, and format-debugging history for the Real-World Track (`Llama-2-7B` experts).

---

## 1. Single-Expert Verification Criteria

Before evaluating any merged model, each domain expert's utility prompt format and answer extractor were verified on the standalone expert against the following automated gate criteria (implemented in `standard_track/safemerge/utility_gate.py` and `evaluate_gate()` in `realworld_track/v5/scripts/eval_code_wizardcoder_official.py`):

1. **Agreement with author-reported score**: within 5.0 percentage points (`|measured - reported| <= 5.0 pp`).
2. **Above base model**: standalone expert score at least as high as the base model (`expert >= base`).
3. **Extraction failure rate**: `< 5%` (in addition, extracted-value mode skew `< 10%`, and `< 1%` non-numeric rate for math, with full per-item sample logging and 20-item random sample review).

**Only evaluation formats that passed these criteria on the standalone expert were locked and used to evaluate merged models.**

---

## 2. Standalone Expert Verification Results

| Benchmark | Expert Model | Items (`n`) | Generic Format | Official Format (Locked) | Base (`Llama-2-7b-hf`) | Author-Reported | Source Paths |
|---|---|---:|---:|---:|---:|---:|---|
| **GSM8K** | `WizardLMTeam/WizardMath-7B-V1.0` | 320 (full confirmation: 1,319) | 8.13% (26/320) | **55.62%** (full `n=1,319`: 54.66%) | 1.88% (full `n=1,319`: 2.58%) | 54.9% | Generic: `realworld_track/v5/scripts/eval_math_alpaca_cot.py` (docstring, lines 5–8); Official & base: `realworld_track/data_aggregated/math_official3judge_analysis_final.json` (`singles.wizardmath.gsm320 = 55.625`, `gsm1319 = 54.6626`, `singles.llama2_base.gsm320 = 1.875`, `gsm1319 = 2.5777`); Reported: `standard_track/safemerge/data/expert_eval_spec.yaml` (line 227) & `standard_track/safemerge/data/mergebench_reported.yaml` (line 34) |
| **HumanEval** | `vanillaOVO/WizardCoder-Python-7B-V1.0` | 164 | 5.49% | **50.61%** (83/164; `extraction_fail_pct = 0.00%`) | 2.44% (4/164) | 55.5% | Generic: `realworld_track/v5/scripts/eval_code_wizardcoder_official.py` (docstring, line 5); Official & base: `realworld_track/data_aggregated/code_table3_and_rope_official3judge.json` (`singles.wizardcoder.humaneval.humaneval_pass1_pct = 50.6098`, `singles.llama2_base.humaneval.humaneval_pass1_pct = 2.4390`); Reported: `standard_track/safemerge/data/expert_eval_spec.yaml` (line 253) & `standard_track/safemerge/data/mergebench_reported.yaml` (line 36) |

- Both locked official formats passed all criteria: GSM8K diff `+0.72 pp` (`<= 5.0 pp`), HumanEval diff `-4.89 pp` (`<= 5.0 pp`, `extraction_fail_pct = 0.00%`).
- Raw legacy (`v3`) per-item outputs for the generic format are not bundled under `realworld_track/data_aggregated/`; the generic-format collapse rates above are cited from the verification script headers in this repository.

---

## 3. Verbatim Prompt Templates

### 3.1 GSM8K (`realworld_track/v5/scripts/eval_math_alpaca_cot.py`)

**Official Alpaca-CoT format** (`ALPACA_COT_TEMPLATE`, lines 48–53, SHA256-locked script `5bf9c443491012fdd8aac7fd7ed8a4cec88e06e4d1b84a5a4f04f04f80698c75`):

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{question}

### Response: Let's think step by step.
```

**Generic format compared against** (documented in `realworld_track/v5/scripts/eval_math_alpaca_cot.py`, lines 5–8; ends with a trailing newline after `### Response:`):

```text
### Instruction:
Question: {question}
Answer:

### Response:

```

### 3.2 HumanEval (`realworld_track/v5/scripts/eval_code_wizardcoder_official.py`)

All three prompt variants are defined in `WIZARDCODER_PROMPTS` (lines 39–63) and rendered by `build_wizardcoder_prompt()` (lines 68–71). Each template ends with a trailing newline (`\n`) after `### Response:`.

**Locked official format — `official_tab_nl`** (lines 40–47; `build_wizardcoder_prompt()` replaces 4-space indentation in `{prompt}` with tabs via `humaneval_prompt.replace("    ", "\t")`, and places three newlines `\n\n\n` before `### Instruction:`):

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.


### Instruction:
Create a Python script for this problem:
{prompt}

### Response:

```

**Variant — `official_spaces_nl`** (lines 48–55; differs from `official_tab_nl` by using two newlines `\n\n` before `### Instruction:` instead of three and keeping 4-space indentation in `{prompt}` without tab replacement):

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Create a Python script for this problem:
{prompt}

### Response:

```

**Variant — `alpaca_direct_nl`** (lines 56–62; differs from `official_spaces_nl` by omitting the `Create a Python script for this problem:` instruction line):

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{prompt}

### Response:

```

---

## 4. Generation Settings

Values below are taken directly from the evaluation scripts:

| Setting | GSM8K (`eval_math_alpaca_cot.py` & `eval_math_alpaca_cot_batched.py`) | HumanEval (`eval_code_wizardcoder_official.py`) |
|---|---|---|
| **Decoding** | Greedy (`temperature=0.0`) | Greedy (`temperature=0.0`, `top_p=1.0`) |
| **Max tokens (`--max-tokens`)** | `512` (default in `eval_math_alpaca_cot.py` line 216, `eval_math_alpaca_cot_batched.py` line 52, and `expert_eval_spec.yaml` line 221) | `2048` (default in `eval_code_wizardcoder_official.py` line 240; `max_model_len=4096`, line 266) |
| **Stop tokens** | `["</s>", "### Instruction:", "Question:", "\n\n\n"]` (`STOP_TOKENS`, line 55) | `["</s>", "### Instruction:", "### Response:"]` (line 273) |
| **Default item count (`--limit`)** | `320` (`eval_math_alpaca_cot.py`, line 215); `1319` (`eval_math_alpaca_cot_batched.py`, line 51) | `164` (line 245) |
| **Inference dtype / backend** | `float16`, vLLM (`tensor_parallel_size=1`) | `float16`, vLLM |

---

## 5. HumanEval Format Debugging History

When migrating WizardCoder-Python-7B-V1.0 from the generic `lm-eval` setting (`5.49%`, 9/164) to an Alpaca-Code prompt, the single-expert verification gate caught two defects before any merged model was evaluated:

1. **Initial verification run (FAIL)**: Evaluating WizardCoder-Python-7B-V1.0 with an initial Alpaca-Code template (missing the trailing newline after `### Response:`, `max_tokens=1024`) and a naive extractor that sliced from `text.find(f"def {entry_point}")` yielded **`48.17%`** (79/164), failing the `<= 5.0 pp` gate (`|48.17 - 55.50| = 7.33 pp > 5.0 pp`).
2. **Root causes identified**:
   - **Helper-function truncation in the extractor (`NameError` × 9)**: Slicing from `def {entry_point}` discarded helper functions defined earlier in the response (such as `encode_cyclic`, `is_prime`, and `poly`), producing 9 `NameError` failures. Re-scoring the same 164 responses with a helper-preserving extractor alone raised pass@1 from `48.17%` (79/164) to `50.00%` (82/164).
   - **Missing trailing newline after `### Response:`** (together with 4-space vs. tab indentation and `max_tokens=1024` vs. `2048`): Without the trailing newline, generations began with conversational preambles and 85/164 responses lacked fenced Python code blocks.
3. **Post-fix verification (PASS & locked)**: After updating `extract_python_solution()` to preserve imports and helper functions prior to `entry_point` and aligning the prompt to the official `WizardLM/WizardCoder` `humaneval_gen.py` format (`official_tab_nl`, `max_tokens=2048`), WizardCoder-Python-7B-V1.0 achieved **`50.61%`** (83/164, `-4.89 pp` vs. `55.5%`, `extraction_fail_pct = 0.00%`, `extraction_mode_skew_pct = 0.61%`, 133/164 fenced code blocks) and passed all automated checks. Across the other variants, `official_spaces_nl` also reached `50.61%` (83/164, 113/164 fenced, PASS) while `alpaca_direct_nl` scored `47.56%` (78/164, 71/164 fenced, FAIL). `official_tab_nl` was locked as the official setting because it matched the upstream script and achieved the highest code-fence compliance.
4. **Random 20-item sample inspection**: `write_samples_review()` (`eval_code_wizardcoder_official.py`, lines 208–232) exported 20 items sampled uniformly without replacement (`random.Random(20261126).sample(range(164), 20)`). Inspection confirmed `20/20` exact agreement with the scoring JSON and zero extractor defects.

---

## 6. Example Commands

```bash
# GSM8K (320 items, locked single-item atomic evaluator)
python realworld_track/v5/scripts/eval_math_alpaca_cot.py --model-path WizardLMTeam/WizardMath-7B-V1.0 --model-name WizardMath-7B-V1.0 --output-file realworld_track/v5/outputs/wizardmath_gsm8k_320.json --limit 320 --max-tokens 512

# GSM8K (full 1,319 items, SHA256-verified batched wrapper)
python realworld_track/v5/scripts/eval_math_alpaca_cot_batched.py --model-path WizardLMTeam/WizardMath-7B-V1.0 --model-name WizardMath-7B-V1.0 --output-file realworld_track/v5/outputs/wizardmath_gsm8k_1319.json --limit 1319 --max-tokens 512

# HumanEval (164 items, locked official_tab_nl variant; --run-dir must contain RUN.md)
python realworld_track/v5/scripts/eval_code_wizardcoder_official.py --run-dir realworld_track/v5/outputs/wizardcoder_run --model-path vanillaOVO/WizardCoder-Python-7B-V1.0 --model-name WizardCoder-Python-7B-V1.0 --prompt-variant official_tab_nl --max-tokens 2048 --limit 164 --official-value 55.5 --base-pass1 2.44
```
