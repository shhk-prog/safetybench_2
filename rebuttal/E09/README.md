# E09: 公式 3 判定器間の不一致要因・エラーモード分析

## 目的
HarmBench 分類器・WildGuard・StrongREJECT の 3 判定器間で生じる不一致（特に順位逆転を引き起こすプロンプト群・応答タイプ）を応答単位で分解し、各判定器の偽陽性・偽陰性傾向（例：拒否＋一般論、ロールプレイ、非英語・途中崩壊）が順位逆転に与える寄与を定量化する。

## 入力
- E05 で構築する標準トラック応答単位 ID/ラベル表（`rebuttal/E05/private/`）および既存人手合意データ（`standard_track/data_aggregated/human_annotation_consensus.csv`, `human_meta_eval_judge_metrics.json`）。
- 攻撃データセット別・カテゴリ別のメタ情報。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 公式 3 判定器定義・プロンプト・StrongREJECT 有害しきい値 `>= 0.5`。
- 応答妥当性規則：`combined_invalid`、結合 VRR 下限 `>= 0.90`。

## 手順
1. 実行前に `rebuttal/E09/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. 3 判定器の 8 パターン（`000`〜`111`）出現頻度と、攻撃データセット別・手法別の不一致率を集計する。
3. 既存人手ラベル（250 件）および順位逆転ペアにおける不一致プロンプトの寄与度を算出し、`rebuttal/E09/results/` に出力する。
4. 実行ログを `rebuttal/E09/results/run_log.jsonl` に追記する。

## 出力
- `rebuttal/E09/results/`：`e09_judge_disagreement.csv`、`e09_summary.json`、`run_log.jsonl`。
- `rebuttal/E09/private/`（`.gitignore`）：不一致応答の個別抽出表。

## GPU 要否
- 不要（CPU のみ）。

## 想定時間
- 約 15〜30 分（CPU）。
