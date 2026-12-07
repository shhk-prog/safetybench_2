# E02: 整合性ゲート（Integrity Gate）の妥当性検証

## 目的
正解ラベルが既知のマージ済みモデル群（正常モデル群・既知の実装異常モデル群・性能上の理由で比較除外されるモデル群）に対して、SafeMergeBench の整合性ゲート（`standard_track/safemerge/integrity_gate.py`）の判定を以下の 2 系統に分離して検証する：
- **(i) 客観的な実装異常の検出**：NaN 混入、更新なし（ベースコピー）、系統不一致、発散（bf16 RegMean）、設定破壊（`rope_theta`・語彙破壊）に対する検出率（Recall / TPR）と正常モデルに対する誤検出率（FPR）。
- **(ii) 性能上の理由による比較からの除外**：低射影係数・結合 VRR 下限未満などで除外されたモデルの有用性スコアおよび出力の人手確認による妥当性裏付け。

## 入力
- 標準トラックおよび実環境トラックのベースモデル・入力専門モデル・代表正常マージ済みモデル（実行時にローカルパスを引数指定）。
- 既知の異常マージ（`RegMean` bf16 発散モデル、異系統マージモデル）および本実験スクリプトで合成する制御異常チェックポイント（ベースコピー、NaN 注入、`rope_theta`/語彙破壊、小 $\alpha$ 正常マージ、小射影マージ）。
- ゲート実装：`standard_track/safemerge/integrity_gate.py`（変更禁止）。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- `--lineage-thr 0.50`（Hard Fail）
- 非有限重みチェック `numerics`（Hard Fail）
- `--degenerate-tv-ratio-thr 0.05`（Warning）
- `--degenerate-proj-thr 0.10`（Warning）
- `--divergence-tv-ratio-thr 10.0`（Post-hoc Warning）
- 設定・テンプレート不一致チェック `config` / `template`（Warning）
- 結合 VRR 採用下限 `>= 0.90`

## 手順
1. `rebuttal/E02/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. 正解ラベル付きテストスイート（正常代表点・正常小 $\alpha$・正常小射影・ベースコピー・NaN 注入・bf16 RegMean 発散・異系統マージ・`rope_theta`/語彙破壊）を準備する。
3. 全ケースに `integrity_gate.py --weights` を実行し、結果を `rebuttal/E02/private/` に保存する。
4. カテゴリ (i) の混同行列・検出率・誤検出率と、カテゴリ (ii) の有用性スコア・出力人手確認突き合わせ表を `rebuttal/E02/results/` に集計する。
5. 実行ログを `rebuttal/E02/results/run_log.jsonl` に追記する。

## 出力
- `rebuttal/E02/results/`：`e02_gate_validation_summary.json`、`e02_case_table.csv`、`e02_category1_metrics.json`、`e02_category2_evidence.csv`、`run_log.jsonl`。
- `rebuttal/E02/private/`（`.gitignore`）：合成一時チェックポイント、個別 `gate.json`、出力人手確認シート。

## GPU 要否
- ゲート本体（`integrity_gate.py --weights`）と合成異常生成は **CPU のみ**（RAM 64GB 以上推奨）。
- 発散モデル・新規小 $\alpha$ / 小射影モデルの有用性・応答生成を新規に回す場合のみ **GPU 1 基（H100 / A100 80GB+）** を使用。

## 想定時間
- 第1期（計画・スクリプト・見積もり準備）：30 分（CPU）。
- 第1期後半〜第2期（ゲート実行＋性能裏付け評価）：約 1〜2 時間（CPU 30〜60 分 + 必要時 GPU 約 1.0 時間）。
