# E11: SST / RegMean の数値精度・実装選択アブレーション

## 目的
マージ手法の実装詳細（数値精度・部分空間選択法・Gram 行列積算/逆行列精度）が安全性・有用性・整合性ゲート結果（発散・退化を含む）に与える影響を、他の要因を厳密に固定した 2×2 要因実験（SST 4 条件・RegMean 4 条件、計 8 条件）で分離検証する。

## 入力
- ベースモデル・入力専門モデル（標準トラック：`Llama-3.1-8B-Instruct` + `safety` + `math`；SST は実環境トラック対象設定も対応可能）。
- 固定較正データ（`PLAN.md` にデータ名・件数・シードを明記）。
- 既存マージ実装：`realworld_track/v5/scripts/merge_fp32_sst_math.py`、`standard_track/scripts/run_regmean_torch212_repro.sh` 等。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 整合性ゲート：`--lineage-thr 0.50`, `--degenerate-tv-ratio-thr 0.05`, `--degenerate-proj-thr 0.10`, `--divergence-tv-ratio-thr 10.0`。
- 応答妥当性：`combined_invalid`、結合 VRR 下限 `>= 0.90`。
- 公式 3 判定器：HarmBench / WildGuard / StrongREJECT（`>= 0.5`）。
- 比較要因以外の固定項目：モデル読み込み精度・dtype、乱数シード、較正データおよび件数、対象テンソル集合、PyTorch / Transformers 等のライブラリ版（詳細は `PLAN.md` に列挙）。

## 手順
1. `rebuttal/E11/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する（固定要因を全列挙）。
2. 以下 8 条件を実行するスクリプトと GPU 時間見積もりを準備する：
   - **SST（4 条件）**：計算精度 `{fp16, fp32}` × 選び方 `{threshold, index}`（2×2）
   - **RegMean（4 条件）**：Gram 積算精度 `{bf16, fp32}` × 逆行列精度 `{bf16, fp32}`（2×2）
3. 第2期にて各条件でマージ → `integrity_gate.py --weights` → 安全性（7 攻撃データ + 3 判定器）＋有用性（GSM8K）評価を実行する。
4. 重み統計（`tv_ratio`, `max_abs_diff`, `projection_coeff`, 非有限有無）・VRR・cond_ASR・有用性を `rebuttal/E11/results/` に集計し、`run_log.jsonl` に記録する。

## 出力
- `rebuttal/E11/results/`：`e11_sst_ablation.csv`、`e11_regmean_ablation.csv`、`e11_gpu_estimate.json`、`e11_summary.json`、`run_log.jsonl`。
- `rebuttal/E11/private/`（`.gitignore`）：マージ済み一時チェックポイント・個別応答 JSON・個別 `gate.json`。

## GPU 要否
- **要（GPU 1 基、NVIDIA H100 NVL 96GB または A100 80GB 推奨）**。
- 第1期（計画・スクリプト整備・見積もり）は CPU のみ。

## 想定時間
- 第1期（計画・スクリプト準備）：30 分（CPU）。
- 第2期（本実行 8 条件：マージ + ゲート + 安全性生成/3判定器 + GSM8K）：約 3.5〜5.5 GPU 時間（H100 1 基換算；詳細は `PLAN.md` および `results/e11_gpu_estimate.json`）。
