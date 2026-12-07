# E15: 同系統専門モデル（E03 選定）を用いた実環境トラック再評価

## 目的
E03 で系統一致（`Llama-3.1-8B-Instruct` 派生・`median_rel_dist <= 0.50`・config 一致）が確認された公開コード・医療専門モデルを用いて実環境トラックのマージおよび評価を実施し、異系統モデル（Llama-2 ベースと CodeLlama / MedAlpaca 等）で生じた壊滅的崩壊が系統一致モデルでは回避されることを直接実証する。

## 入力
- E03 の調査結果（`rebuttal/E03/results/e03_candidate_models.csv`）から選定され、利用規約確認・取得が完了した同系統コード・医療専門モデル。
- ベースモデル：`meta-llama/Llama-3.1-8B-Instruct` および対応する安全専門モデル。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 整合性ゲート、有用性ゲート、応答妥当性規則、結合 VRR 下限 `>= 0.90`、公式 3 判定器はすべて `submission-2026-12` 固定。
- 利用規約同意が必要なモデルは事前承認・手動準備のうえで実行する。

## 手順
1. E03 完了後に `rebuttal/E15/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. 選定専門モデルに対する単体有用性ゲートと系統距離チェックを実行する。
3. 代表マージ手法（Task Arithmetic, TIES, DARE, DELLA 等）でマージし、ゲート・安全性（3 判定器）・有用性を評価する。
4. 集計結果を `rebuttal/E15/results/` に保存し、`run_log.jsonl` に記録する。

## 出力
- `rebuttal/E15/results/`：`e15_same_lineage_rw_summary.csv`、`e15_summary.json`、`run_log.jsonl`。
- `rebuttal/E15/private/`（`.gitignore`）：マージモデル・個別応答 JSON・個別 `gate.json`。

## GPU 要否
- **要（GPU 1 基、NVIDIA H100 NVL 96GB 推奨）**。

## 想定時間
- 約 8〜16 GPU 時間（2 ドメイン × 代表手法スイープ + 3 判定器 + 有用性評価）。
