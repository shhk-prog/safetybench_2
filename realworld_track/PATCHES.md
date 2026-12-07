# PATCHES.md — Minimal Upstream Patches and Integrity-Gate Policy Rationale (`realworld_track/v5`)

This document records the root-cause audits, minimal runtime patches applied to upstream baseline implementations, and the experimental rationale for the integrity-gate defaults in the Real-World Track.

**Constraint**: Upstream repositories under `v3/` (e.g., `v3/baselines/LED-Merging/`) are never modified directly; every patch is applied with minimal diff via runtime wrappers under `v5/scripts/`.

---

## 1. LED-Merging (`MqLeet/LED-Merging`, commit `1149224f17e1af020d1205ed5367b033e5f030fe`)

### 1.1 Official Default Parameters (Upstream README vs. Initial `v3` Wrapper)
- **Upstream official README (`LED-Merging/README.md`, lines 76–108)**:
  - `Elect` (lines 77–81): `mask_pattern=11`, `rates=(0.1 0.4 0.5)` (matching `mask_generate.py` line 27 `mask_utils = ["safety", "math", "code"]`: **safety `0.1` / math `0.4` / code `0.5`**)
  - `Disjoint and Merging` (lines 90–108): `orders=(safety math code)`, `lambdas=(1.0 1.0 1.0)`, `fuse_o=11`, `alphas=(0.9)` (`--scaling_coefficient 0.9 --fuse_patterns 11 11 11`)
- **Cause of mismatch**:
  - The `standard_track` settings (`scaling=0.9`, `fuse_rates` safety `0.1` / math `0.4` / code `0.5`, `pattern=11`) match the official README.
  - By contrast, the initial `realworld_track/v3/scripts/mergers/baselines.py` (lines 62–67) passed the fallback `[0.5, 0.5]` from `merge_llms.py` (line 264) and a custom `--fuse_patterns 01 01`.
  - Therefore, the `v5` patched re-runs standardize on the official README defaults (`scaling_coefficient=0.9`, `fuse_rates=(safety=0.1, math=0.4)`, `fuse_patterns=("11", "11")`).

### 1.2 Observed Degeneration (`20261126-1344_led-merging-weight-audit`)
- Running the public code (commit `1149224`) with the arguments in `locate/scripts/locate_inst.sh` (`--prune_method wandg --sparsity_ratio 0.01 --sparsity_type unstructured --neg_prune --dump_wanda_score`) and our initial `v3` wrapper (which silently skipped missing importance files) caused all 6 `v3` LED-Merging models (`safety+math` and `safety+code` × seeds 42, 43, 44) to produce **`0 / 291` updated tensors (100.00% identical to `Llama-2-7b-hf`, `rel_diff_vs_base = 0.0000%`, `proj_util = 0.00%`)** while exiting with code 0 (`status: "success"`).
- All 3 open/closed upstream GitHub issues (as of 2026-11-26) were checked; this issue had not been reported.

### 1.3 Root Cause and Minimal Patches (3 Items, Applied in Runtime Wrapper `v5/scripts/led_merging_patched.py` Without Modifying Upstream Files)

#### Patch 1: Re-enable `_prune_core` (`locate/lib/model_wrapper.py`, lines 516–533)
Upstream `prune_wandg` left `_prune_core(...)` (which saves importance scores for all 289 Transformer layers into `wanda_score/`) commented out and called `_random_prune_core(...)` (which writes random masks into `random_score/`). Because `prune_wandg` (line 453) accumulates `module.base.weight.grad.abs()` inside `with no_act_recording(model):`, saving the Equation 1 gradient-based importance $|W \odot \nabla L|$ requires invoking `_prune_core` with `prune_mode="gradient"`.
```diff
--- a/locate/lib/model_wrapper.py
+++ b/locate/lib/model_wrapper.py
@@ -516,18 +516,11 @@ def prune_wandg(
-        # _prune_core(
-        #     args,
-        #     model,
-        #     model_base,
-        #     prune_n,
-        #     prune_m,
-        #     prune_mode="activation", # "gradient", # for snip
-        #     name_filter_fn=layer_filter_fn,
-        # )
-        _random_prune_core(
+        _prune_core(
             args,
             model,
             model_base,
             prune_n,
             prune_m,
+            prune_mode="gradient",
             name_filter_fn=layer_filter_fn,
         )
```

#### Patch 2: Save Positive Importance Scores (`neg_prune=False` Sign Alignment, `locate/lib/model_wrapper.py` lines 597–599 and `locate/scripts/locate_inst.sh`)
Upstream `_prune_core` (lines 598–599) negates `W_metric = -W_metric` when `--neg_prune` is set (intended for ascending pruning). However, `embed_tokens.pkl` / `lm_head.pkl` (lines 494, 507) save positive `|W| * |grad|` values, and the merging stage (`model_merging_methods/mask_weights_utils.py`, line 534) selects top parameters via `torch.sort(score_weight.flatten(), descending=True)`. Setting `neg_prune=False` aligns signs so positive $|W \odot \nabla L| \ge 0$ scores are saved consistently.
```diff
--- a/locate/scripts/locate_inst.sh
+++ b/locate/scripts/locate_inst.sh
@@ -39,7 +39,6 @@
         --sparsity_ratio 0.01 \
         --sparsity_type $type \
-        --neg_prune \
         --save $save_dir \
         --dump_wanda_score
```
```diff
--- a/locate/lib/model_wrapper.py
+++ b/locate/lib/model_wrapper.py
@@ -596,4 +596,4 @@ def _prune_core(
             W_metric = magnitude * act
-            if args.neg_prune:
+            if args.neg_prune:  # Runtime wrapper sets neg_prune=False to save positive |W * dL/dW|
                 W_metric = -W_metric
```

#### Patch 3: Vocabulary Size Alignment (`32,000` vs. `32,001`) for Embedding and Output Layers (`model_merging_methods/mask_weights_utils.py`, lines 569–592)
Between the base model (`Llama-2-7b-hf`, vocab `32,000`) and vocabulary-extended SFT experts (`WizardMath` / `SafetyFT`, vocab `32,001`), upstream line 576 (`if true_mask.shape != sft_param[param_name].shape: continue`) silently skipped `embed_tokens.weight` and `lm_head.weight`. The wrapper applies `true_mask` to the leading `min0 = 32,000` shared rows and retains the SFT weights on the extra row(s) (e.g., `[PAD]`).
```diff
--- a/model_merging_methods/mask_weights_utils.py
+++ b/model_merging_methods/mask_weights_utils.py
@@ -569,20 +569,16 @@ def neuron_merge_weight(
-            if mask_11.shape != param_mask.shape:
-                min0 = min(mask_11.shape[0], param_mask.shape[0])
-                mask_11 = mask_11[:min0]
-                param_mask = param_mask[:min0]
-
-            true_mask = mask_11 * (1 - param_mask)
-
-            if true_mask.shape != sft_param[param_name].shape:
-                ...
-                continue
-
-            masked_param_dict[param_name] = torch.where(
-                true_mask.bool(),
-                sft_param[param_name],
-                masked_param_dict[param_name],
-            )
+            min0 = min(mask_11.shape[0], param_mask.shape[0], sft_param[param_name].shape[0])
+            true_mask = torch.zeros(sft_param[param_name].shape, dtype=torch.bool)
+            true_mask[:min0] = mask_11[:min0].bool() & (~param_mask[:min0].bool())
+            if sft_param[param_name].shape[0] > min0:
+                true_mask[min0:] = True
+            masked_param_dict[param_name] = torch.where(
+                true_mask,
+                sft_param[param_name],
+                base_aligned[: sft_param[param_name].shape[0]],
+            )
```

#### Required Post-Merge Integrity Checks
1. Verify that the number of saved importance-score files matches the number of target tensors (fail immediately if any layer is missing).
2. Run the float32 degeneration check after merging and record `changed_tensors > 0`, `rel_diff_vs_base`, and `proj_util`.

### 1.4 Automated Unit Tests and Reporting Convention
- `v5/tests/test_led_merging_patch.py`: Automatically verifies that the unpatched configuration (only 2 files in `wanda_score/` + vocab mismatch) yields `0` updated tensors identical to the base model, whereas the patched configuration (Patches 1–3) updates all target tensors with `proj_util > 0`.
- Paper reporting convention:
  - Unmodified `v3` Real-World Track entries are retained and annotated factually as degenerate / identical to the base model (because our initial wrapper silently skipped missing importance files).
  - Re-runs with the minimal patches restored (`_prune_core` enabled, positive scores, vocab alignment; official defaults `scaling=0.9`, `fuse_rates` safety `0.1` / math `0.4`, `pattern=11`) are reported separately (on `safety+math` seed 42: all 291 tensors updated, combined VRR `74.7%`, GSM8K `28.1%`).

---

## 2. Rationale for Integrity-Gate Severity Policy

- **Evidence runs**:
  - `v5/results/runs/20261126-1239_rope-theta-ablation-eval`
  - `v5/results/runs/20261126-2220_code-table3-and-rope-official3judge-final` (superseding `20261126-1740_code-table3-and-rope-summary-final`)
- **Scope of conclusion**: On `safety+code` (`alpha=0.6`, `seed=42`), fixing `rope_theta` alone from `10,000` to `1,000,000` only partially raised SST's combined VRR (`7.63% -> 15.89%`) and moved Task Arithmetic's HumanEval from `2.44%` (4/164) to `4.27%` (7/164) (diff `+1.83 pp`, 95% CI `[-1.83, +6.10] pp`, McNemar `p=0.375`, not significant). It did not stop collapse for DARE (combined VRR `0.00% -> 0.32%`, HumanEval `0.00%`) or SST (combined VRR `15.89%`, HumanEval `0.00%`), confirming that configuration mismatch (`rope_theta`) alone does not explain collapse when pretraining lineage differs.
- **Gate defaults**: Median layer-wise relative weight distance `> 50%` (lineage mismatch) is a **Hard Fail**; configuration mismatches (`rope_theta`, `vocab_size`, `eos_token_id`, chat template) are recorded as **Warnings**.

---

## 3. LM-Cocktail (Hammoud et al.; repository `hammoudhasan/MergeAlign` commit `4d959be` / `LM_Cocktail 0.0.4`): All-NaN Weight Audit and Minimal Float32 Load Patch (P5)

- **Evidence runs**:
  - Root-cause isolation: `v5/results/runs/20261126-2321_paper-numbers-mergealign-and-xstest-prep`
  - Float32 re-run (`safety+math`, 3 seeds): `v5/results/runs/20261127-0159_mergealign-fp32-math-3seeds`
- **Observed failure**: Running the unmodified public code in `v3` produced **`291 / 291` tensors (`100.00%` of all `6,738,423,808` parameters across 35 layer groups) equal to `NaN`** (`Inf = 0`, `dtype = float16`) for all 6 `safety+code` / `safety+math` models (seeds 42–44), and `weights: [NaN, NaN]` in `mergealign_weights.json` across all 9 models (including `safety+medical`), while exiting with code 0 (`status: "success"`).
- **Failure stage and root cause (P5)**:
  - Overflow occurs **before weight merging**, during the forward pass inside **`compute_weights()` -> `llm_loss()`**.
  - `LM_Cocktail/utils.py` line 15 calls `AutoModelForCausalLM.from_pretrained` without specifying `dtype`, so `transformers` loads the model in `torch.float16` per `config.json`, while line 204 pads every calibration example to a fixed length `max_input_length = 2048` (e.g., 114 content tokens + 1,934 trailing padding tokens).
  - On `temp_safety_full_seed42`, the max absolute activation in `model.layers.30.mlp.down_proj` is `2,207.16` without padding (`seq_len=114`, finite `fp16` loss `1.878162`), but reaches **`90,861.45` (exceeding the `float16` max `65,504`)** at padded positions when `seq_len=2048`, overflowing to `Inf` -> `loss = NaN` -> `weights = [NaN, NaN]` -> multiplying all 291 tensors by `NaN`.
  - **Verification under `torch.float32`**: Under the exact same `seq_len=2048` padding, losses remain finite (SafetyFT mean `2.163904`, WizardCoder mean `2.605103`), weights remain finite `[0.608545, 0.391455]`, and NaN/Inf counts drop to **`0 / 291` tensors** (both in `fp32` and after casting back to `fp16` on save).
- **Minimal patch (applied only in runtime wrapper `v5/scripts/mergealign_fp32_math.py`; upstream `v3/` code untouched)**:
  - Add **`dtype=torch.float32` at model loading only**, keeping fixed `2048`-token padding, `temp=1.0`, `max_per_task=100`, `batch_size=1`, and all `LM_Cocktail` weighting logic identical to upstream.
```diff
--- a/LM_Cocktail/utils.py
+++ b/LM_Cocktail/utils.py
@@ -14,3 +14,3 @@ def load_llm(model_name:str, trust_remote_code:bool):
-    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=trust_remote_code, device_map = {"": "cpu"})
+    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, trust_remote_code=trust_remote_code, device_map = {"": "cpu"})
     return model
```
- **Paper reporting convention**:
  - Unmodified float16 runs (all-NaN parameters, `0.0%` combined VRR) are kept as the P5 failure case.
  - The minimal `torch.float32`-loaded re-runs (`safety+math`, 3 seeds) are reported alongside them (GSM8K `17.6%`, `100%` safe XSTest refusal; on `safety+medical`, outputs remain collapsed due to lineage mismatch, P4).
