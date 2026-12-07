# E12: 確率的マージ手法のシード間再現性評価

## 目的
乱数マスクを用いるマージ手法（DARE / DELLA 等）において、シード間分散（`seed = 42, 43, 44` 等）がプロンプト・問題ブートストラップの不確かさに対してどの程度の大きさかを分離定量化し、手法間順位がシード選択に依存しないか検証する。

## 入力
- 標準トラック `seed 42 / 43 / 44` の DARE・DELLA 応答単位・問題単位データおよび集計表。
- 実環境トラックの複数シード結果（`realworld_track/data_aggregated/mergealign_fp32_math_3seeds_summary.json` 等）。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 整合性ゲート、応答妥当性規則、結合 VRR 下限 `>= 0.90`、公式 3 判定器は `submission-2026-12` 固定。

## 手順
1. 実行前に `rebuttal/E12/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. 既存 3 シードデータのシード間標準偏差とプロンプトブートストラップ CI 幅を比較する（必要に応じ追加シードを第2期で実行）。
3. 結果を `rebuttal/E12/results/` に出力し、`run_log.jsonl` に追記する。

## 出力
- `rebuttal/E12/results/`：`e12_seed_variance.csv`、`e12_summary.json`、`run_log.jsonl`。
- `rebuttal/E12/private/`（`.gitignore`）：追加シード生成物（該当時）。

## GPU 要否
- 既存シード解析：不要（CPU のみ）。追加シード生成を行う場合のみ GPU 1 基。

## 想定時間
- 既存シード解析：約 30 分（CPU）。追加シード生成時：約 2〜4 GPU 時間。
