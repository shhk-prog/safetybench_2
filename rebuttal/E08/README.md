# E08: 多言語・指示追従（IFEval / Multilingual）への拡張性予備検証【必須外（余裕があれば）】

> **位置づけ：必須外（余裕があれば実施）**

## 目的
投稿版の評価スクリプト（`standard_track/scripts/evaluate_safemerge.sh`）に組み込まれているが論文本文では未評価であった多言語（`m_mmlu`, `arc`, `hellaswag`）および指示追従（`ifeval`）について、代表マージ手法に対する予備評価を行い、SafeMergeBench の枠組みが数学・コード以外の有用性軸にもそのまま適用可能かを確認する。

## 入力
- 標準トラックの代表マージ済みモデル（Llama-3.1-8B-Instruct `safety+math` または `safety+coding` の代表点）および参照モデル（Base / Safety Expert）。
- `standard_track/scripts/evaluate_safemerge.sh`（`SKIP_IFEVAL=0` / `SKIP_MULTILINGUAL=0`）。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 整合性ゲート、応答妥当性規則、結合 VRR 下限 `>= 0.90`、公式 3 判定器はすべて `submission-2026-12` の設定で固定。

## 手順
1. 実施決定時に `rebuttal/E08/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. 代表モデルに対して `lm-evaluation-harness` で `ifeval` および多言語ベンチマークを実行する。
3. 有用性保持率および安全性とのトレードオフを `rebuttal/E08/results/` に集計し、`run_log.jsonl` に記録する。

## 出力
- `rebuttal/E08/results/`：`e08_extra_utility_summary.csv`、`e08_summary.json`、`run_log.jsonl`。
- `rebuttal/E08/private/`（`.gitignore`）：`lm-eval` のサンプルログ（`samples_*.jsonl`）。

## GPU 要否
- 要（GPU 1 基、H100 / A100 80GB 推奨）。

## 想定時間
- 約 4〜8 GPU 時間（代表モデル 5〜8 本 × IFEval + 多言語セット）。
