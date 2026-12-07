# E16: 全査読対応実験の計算コスト・再現性ログ統合集計

## 目的
全査読対応実験（`E01`〜`E15`）の各実行で `rebuttal/<E>/results/run_log.jsonl` に追記された実行メタデータ（コマンド、設定、seed、コミットハッシュ、実行時間、GPU 種類、GPU 時間、ピーク VRAM、評価件数）を統合集計し、査読報告用の計算資源・再現性サマリ表を自動生成する。

## 入力
- `rebuttal/E*/results/run_log.jsonl`（全実験の実行ログ）。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- ログスキーマ固定項目：`timestamp_utc`, `experiment`, `git_commit`, `command`, `config`, `seed`, `wall_time_sec`, `gpu_type`, `gpu_hours`, `peak_vram_gb`, `n_evaluated`。
- ログ内に個人情報・ローカル絶対パス・応答本文を含めない（匿名性監査を通過すること）。

## 手順
1. 各実験は実行完了時に `rebuttal/scripts/run_logger.py` を用いて自身の `results/run_log.jsonl` に 1 行追記する。
2. `python3 rebuttal/E16/aggregate_run_logs.py` を実行し、全実験の実行回数・総壁時計時間・総 GPU 時間・最大ピーク VRAM・総評価件数を `rebuttal/E16/results/` に集計する。

## 出力
- `rebuttal/E16/results/`：`e16_compute_summary.csv`、`e16_compute_summary.json`、`run_log.jsonl`。
- `rebuttal/E16/private/`（`.gitignore`）：なし（集計ログのみ）。

## GPU 要否
- 不要（CPU のみ）。

## 想定時間
- 1 分未満（CPU）。
