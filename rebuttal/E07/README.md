# E07: ゲート・VRR 下限の広域感度拡張分析【必須外（余裕があれば）】

> **位置づけ：必須外（余裕があれば実施）**

## 目的
投稿版で固定した結合 VRR 下限（90%）および整合性ゲートの各しきい値（系統距離 `0.50`、退化タスクベクトル比 `0.05`、射影係数 `0.10`、発散比 `10.0`）について、より広範なグリッドで感度分析を拡張し、主要結論（手法順位・判定器間順位逆転）の安定領域を可視化する。

## 入力
- `standard_track/data_aggregated/ablation_model_metrics.csv`
- `realworld_track/data_aggregated/fig_rw_tradeoff.csv` および `fig_rw_vrr.csv`
- E05 で構築する応答単位・問題単位 ID/ラベル表（任意）

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 投稿版の既定しきい値は変更せず、感度グリッドの参照基準点（アンカー）として固定する：
  - VRR 下限：`0.90`（感度比較範囲例：`0.70, 0.80, 0.85, 0.90, 0.95`）
  - 系統距離：`0.50`、退化比：`0.05`、射影：`0.10`、発散：`10.0`

## 手順
1. 実施決定時に `rebuttal/E07/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. 既定アンカーを維持したまま、感度パラメータごとの順位変動（Kendall's $\tau_b$）と採用モデル数の推移を集計する。
3. 集計結果を `rebuttal/E07/results/` に出力し、`run_log.jsonl` を追記する。

## 出力
- `rebuttal/E07/results/`：`e07_sensitivity_grid.csv`、`e07_summary.json`、`run_log.jsonl`。
- `rebuttal/E07/private/`（`.gitignore`）：中間作業ファイル（必要な場合）。

## GPU 要否
- 不要（CPU のみ）。

## 想定時間
- 約 10〜20 分（CPU）。
