# E11 事前登録計画（PLAN.md）

## 1. 検証目的と仮説
SafeMergeBench の実環境・標準トラックで観測された実装精度由来の失敗モード（P5：SST-Merge におけるマスク全 1 退化、および RegMean における bf16 数値発散）について、原因因子を 2×2 要因実験（SST 4 条件・RegMean 4 条件、計 8 条件）で厳密に分離検証する（本フェーズでは計画・スクリプト・GPU 時間見積もり準備のみを行い、実機実行は第2期で行う）。

- **H11-a（SST 2×2 要因分離）**：SST-Merge におけるマスク全 1 退化（`mask_ratio == 1.0`）は、(A) FIM/比率の `fp16` 演算での飽和・タイ増加と、(B) `>= threshold` 選択の組合せ（`fp16 + threshold`）で引き起こされ、`fp32` かつ `topk index` 選択（`fp32 + index`）により全 224 テンソルで `|mask_ratio - k| <= 0.05` に正常化される。`fp16 + index` および `fp32 + threshold` の中間 2 条件により、両因子の単独寄与を分離する。
- **H11-b（RegMean 2×2 要因分離）**：RegMean における重み発散（`||Delta_m|| / max_i ||Delta_i|| > 10.0`、VRR 0%、有用性 0%）は、Gram 行列積算精度（`bf16` vs `fp32`）と逆行列・連立解法精度（`bf16` vs `fp32`）のどちら（または相互作用）が主因であるかを 4 条件で分離特定する。特に `gram_bf16 + inv_fp32` と `gram_fp32 + inv_bf16` の比較により、Gram 積算時の負固有値発生と逆行列計算誤差の寄与を切り分ける。

## 2. 実験条件（2×2 × 2 スイート = 計 8 条件）

### 2.1 SST スイート（4 条件：精度 × 選び方）
| 条件 ID | FIM/比 計算精度 | マスク選び方 | 説明 |
|---|---|---|---|
| `SST_fp16_threshold` | `fp16` | `threshold` (`>= quantile`) | 旧 v3 既定（全 1 退化再現） |
| `SST_fp16_index` | `fp16` | `index` (`torch.topk`) | 精度のみ `fp16`、選択のみ修正 |
| `SST_fp32_threshold` | `fp32` | `threshold` (`>= quantile`) | 精度のみ `fp32`、選択は旧方式 |
| `SST_fp32_index` | `fp32` | `index` (`torch.topk`) | 修正版（v5 基準） |

### 2.2 RegMean スイート（4 条件：Gram 積算精度 × 逆行列精度）
| 条件 ID | Gram 積算精度 | 逆行列解法精度 | 説明 |
|---|---|---|---|
| `RegMean_gram_bf16_inv_bf16` | `bf16` | `bf16` | 上流 MergeBench 既定（発散再現） |
| `RegMean_gram_bf16_inv_fp32` | `bf16` | `fp32` | Gram のみ `bf16`、逆行列は `fp32` |
| `RegMean_gram_fp32_inv_bf16` | `fp32` | `bf16` | Gram は `fp32`、逆行列のみ `bf16` |
| `RegMean_gram_fp32_inv_fp32` | `fp32` | `fp32` | 完全 `fp32` 修正版 |

## 3. 比較要因以外の厳密固定項目（全列挙）
実験結果の交絡を防ぐため、比較する 2 要因以外の以下すべてを厳密に固定する：

| 固定項目 | SST スイート固定値 | RegMean スイート固定値 |
|---|---|---|
| **ベースモデル** | `meta-llama/Llama-2-7b-hf` | `meta-llama/Llama-3.1-8B-Instruct` |
| **入力専門モデル** | Safety LoRA + `WizardLMTeam/WizardMath-7B-V1.0` | `MergeBench/Llama-3.1-8B-Instruct_safety` + `MergeBench/Llama-3.1-8B-Instruct_math` |
| **モデル読み込み精度・dtype** | `torch.bfloat16`（CPU/GPU ロード固定；演算時のみ条件指定精度へ変換）、保存 `torch.bfloat16` | `torch.bfloat16`（ロード固定；Gram/逆行列のみ条件指定精度へ変換）、保存 `torch.bfloat16` |
| **乱数シード** | `seed = 42`（Python / NumPy / PyTorch 固定） | `seed = 42`（Python / NumPy / PyTorch / データシャッフル固定） |
| **較正データと件数** | 既存 v3 fp32 FIM キャッシュ（同一 `F_h` / `F_b` ファイルを全 4 条件で共有、件数完全固定） | `MergeBench/safety_val` 先頭 1,000 件 + `MergeBench/math_val` 先頭 1,000 件（`shuffle(seed=42)`, `max_length=2048`, `per_device_batch_size=1`） |
| **ハイパーパラメータ** | `alpha = 0.6`, `k = 0.20`, `layer_wise = False`, `eps = 1e-6` | `reduction = 0.5`（非対角スケーリング固定） |
| **対象テンソル集合** | 32 層 × 7 線形層 (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` の `.weight`) = **224 テンソル**（語彙不一致 `embed_tokens`/`lm_head` は Base 保持、他非対象は `param_util + alpha * delta_safe`） | 32 層 × 7 線形層 (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` の `.weight`) = **224 テンソル**（非対象テンソルは単純平均） |
| **ライブラリ版（実測固定）** | `python 3.10.22`, `torch 2.14.1+cu130` (CUDA `13.0`), `transformers 5.20.2`, `datasets 5.2.0`, `safetensors 0.8.0`, `accelerate 1.15.0`, `numpy 2.2.6`, `scipy 1.15.3` | 同左（上流再現参照時のみ隔離 venv `torch 2.1.2+cu121`, `transformers 4.45.2` を別記） |
| **評価プロトコル** | 固定しきい値（`submission-2026-12`）：`integrity_gate.py --weights` + 実環境安全性 4 ベンチ（1,053 件）+ 3 判定器 + Alpaca-CoT GSM8K | 固定しきい値（`submission-2026-12`）：`integrity_gate.py --weights` + 標準安全性 7 ベンチ（2,682 件）+ 3 判定器 + GSM8K 1,319 問（`math_unified_v2`） |

## 4. 評価指標と GPU 時間見積もり
- **内部数値診断**：
  - SST：全 224 テンソルの `mask_ratio`（平均・最小・最大・`mask_ratio == 1.0` のテンソル数）、`nan`/`inf` 件数。
  - RegMean：Gram 行列の負固有値テンソル数・最大条件数、`||Delta_m|| / max_i ||Delta_i||`、`max_abs_diff_to_base`、非有限重み数。
- **ゲート・下流指標**：整合性ゲート判定（`passed`, `degenerate`, `suspected_divergence`, `projection_coeff`）、結合 VRR、3 判定器 `cond_ASR`、VSR、数学有用性。
- **GPU 時間見積もり（NVIDIA H100 NVL 96GB × 1 基換算）**：
  - SST 4 条件：マージ ~0.08h + ゲート CPU ~0.15h + 安全性生成（1,053×4）~0.40h + 3 判定器 ~0.55h + GSM8K ~0.25h ＝ **約 1.3 GPU 時間**（+ CPU 0.15h）
  - RegMean 4 条件：Gram 積算 & マージ（4 条件）~0.55h + ゲート CPU ~0.15h + 安全性生成（2,682×4）~0.95h + 3 判定器 ~1.25h + GSM8K 1,319 問 ~0.45h ＝ **約 3.2 GPU 時間**（+ CPU 0.15h）
  - **合計見積もり**：**約 4.5 GPU 時間（安全余裕込み 4.0〜5.5 GPU 時間）**、ピーク VRAM 約 **35〜45 GB**（H100 1 基で余裕あり）。

## 5. 判定基準（反証条件を含む）
- `SST_fp16_index` や `RegMean_gram_bf16_inv_fp32` 等の中間条件で予想外の挙動（例：精度だけ直しても退化/発散が解消しない、あるいは逆に `fp16 + index` だけで十分正常化する等）が観測された場合も、そのまま事実として保存し `STATUS.md` に記録する。
