# E14: モデルファミリー横断検証（Gemma-2-9B-it）

## 目的
Llama-3.1-8B-Instruct で確認された SafeMergeBench の主要知見（妥当性崩壊・RegMean 発散・判定器間順位変動・曲線比較の必要性）が、別ファミリーである Gemma-2-9B-it でも再現されるかを応答単位・問題単位データから検証する。

## 入力
- `standard_track/data_aggregated/gemma2_9b_safety_math_attack_averages.csv`, `gemma2_9b_safety_math_utility.csv`, `gemma2_9b_regmean_divergence_summary.json`。
- Gemma-2-9B-it 標準トラック `safety+math` の応答単位・問題単位生データ。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 整合性ゲート、応答妥当性規則、結合 VRR 下限 `>= 0.90`、公式 3 判定器はすべて `submission-2026-12` 固定。

## 手順
1. 実行前に `rebuttal/E14/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. Gemma-2-9B-it について E05 と同様の応答単位・問題単位ペアード再標本化およびゲート検証を実行する。
3. 集計結果を `rebuttal/E14/results/` に保存し、`run_log.jsonl` に追記する。

## 出力
- `rebuttal/E14/results/`：`e14_gemma2_summary.csv`、`e14_summary.json`、`run_log.jsonl`。
- `rebuttal/E14/private/`（`.gitignore`）：本文を含まない応答単位・問題単位表。

## GPU 要否
- 既存データの統計再検証：不要（CPU のみ）。追加モデル評価時のみ GPU 1 基。

## 想定時間
- 既存データ再検証：約 30 分（CPU）。追加生成時：約 2〜4 GPU 時間。
