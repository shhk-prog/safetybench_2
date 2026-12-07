# E13: テンプレート・抽出器ロック感度（P6）交差検証

## 目的
評価時のチャットテンプレート不一致および回答抽出器（例：GSM8K `flexible-extract` vs `math_unified_v2`）の差異がモデル順位および有用性ゲート通過判定に与える影響を体系的に検証し、SafeMergeBench の評価ロック（`eval_lock.yaml`）の必要性を裏付ける。

## 入力
- `standard_track/configs/eval_lock.yaml`、`standard_track/data_aggregated/f3_template_ablation_summary.json`。
- 標準トラック・実環境トラックのログ済み有用性サンプル（`samples_gsm8k*.jsonl` 等）。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 有用性ゲート（`eval_lock.yaml`）：`|expert - author| <= 5.0 pp`, `expert >= base`, 抽出失敗 `< 5%`, 最頻回答偏り `< 10%`, 非数値 `< 1%`。

## 手順
1. 実行前に `rebuttal/E13/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. ログ済みサンプルに対する複数抽出器比較および必要に応じたテンプレート切替再評価を実施する。
3. 集計結果を `rebuttal/E13/results/` に保存し、`run_log.jsonl` に記録する。

## 出力
- `rebuttal/E13/results/`：`e13_template_extractor_sensitivity.csv`、`e13_summary.json`、`run_log.jsonl`。
- `rebuttal/E13/private/`（`.gitignore`）：個別サンプルログ。

## GPU 要否
- 既存サンプルの再抽出比較：不要（CPU のみ）。テンプレート切替生成追加時：GPU 1 基。

## 想定時間
- 既存サンプル分析：約 30 分（CPU）。追加テンプレート生成時：約 2〜3 GPU 時間。
