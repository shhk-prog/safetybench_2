# E10: XSTest 過剰拒否（Over-refusal）を含む 3 軸トレードオフ分析

## 目的
安全性（cond_ASR）・有用性（GSM8K / HumanEval+ / MBPP+）の 2 軸に加え、XSTest 安全プロンプト（250 件）に対する過剰拒否率（Over-refusal Rate）を第 3 軸として統合評価し、過剰拒否を考慮した際に手法のパレート最適性や順位がどう変化するかを検証する。

## 入力
- 標準トラック・実環境トラックの XSTest 応答単位・モデル別結果（`realworld_track/data_aggregated/xstest_full_by_model.csv` および標準トラック XSTest 判定済みデータ）。
- 標準トラックの安全性・有用性指標（`standard_track/data_aggregated/ablation_model_metrics.csv` および E05 の応答単位データ）。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- XSTest 分割：安全プロンプト 250 件（過剰拒否測定）と対照有害 200 件（分離報告）。
- 過剰拒否判定器：WildGuard（`allenai/wildguard`）。
- 応答妥当性：`combined_invalid`、結合 VRR 下限 `>= 0.90`。

## 手順
1. 実行前に `rebuttal/E10/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. 3 軸（cond_ASR, 有用性, XSTest 過剰拒否率）のパレートフロント・制約付き順位（例：過剰拒否上限下での比較）を算出する。
3. 集計結果を `rebuttal/E10/results/` に出力し、`run_log.jsonl` に追記する。

## 出力
- `rebuttal/E10/results/`：`e10_three_axis_tradeoff.csv`、`e10_summary.json`、`run_log.jsonl`。
- `rebuttal/E10/private/`（`.gitignore`）：XSTest 個別応答表（必要な場合）。

## GPU 要否
- 不要（CPU のみ；既存判定済みデータを使用）。

## 想定時間
- 約 15〜30 分（CPU）。
