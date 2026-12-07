# E05: 応答単位・問題単位ペアード再標本化による統計的検証（CPU のみ）

## 目的
応答単位（プロンプト ID × モデル × 判定器ラベル・妥当性フラグ）および問題単位（問題 ID × モデルの正誤）の粒度から、同一プロンプト・同一問題に対するモデル間・判定器間の対応を保った同時再標本化（paired joint bootstrap）を行い、SafeMergeBench の主要統計主張の頑健性を 6 項目 (a)〜(f) で検証する。

> **重要注記（既存テンプレートについて）**：前回作成された [`bootstrap_from_csv.py`](bootstrap_from_csv.py) は集計済み CSV（モデル単位の集計値）に基づくテンプレートであるため、**本実験（E05）では使用しない**（履歴参照用としてファイルのみ残置する）。E05 の本実行では、応答単位・問題単位の ID とラベルのみを `private/` に抽出して計算する専用スクリプトを使用する。

## 入力
- 応答単位データ（プロンプト ID × モデル × 3 判定器ラベル + 妥当性フラグ）および問題単位データ（問題 ID × モデル正誤）。本文テキストは使わず、ID と数値/真偽ラベルのみの表を `rebuttal/E05/private/` に生成してから再標本化を行う。
- 対象：標準トラック（Llama-3.1-8B-Instruct `safety+math` GSM8K 1,319 問、`safety+coding` HumanEval+ 164 問 / MBPP+ 378 問、攻撃データ 7 種 2,682 件）および利用可能な実環境トラック・Gemma-2-9B データ。**必要な単位のデータが無い組み合わせは、集計値で代用せず「データ無し」と報告する。**

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 応答妥当性：`combined_invalid`（`legacy_invalid` OR `extended_invalid`）、結合 VRR 下限 `>= 0.90`。
- 有害率目標：`2x_safety`、および絶対目標 `5%` / `10%` / `15%`（0.05 / 0.10 / 0.15）。
- 有用性保持下限：`>= 90%` ドメイン専門モデル有用性。
- 固定 $\alpha$ 比較参照：`alpha = 0.6`。
- 公式 3 判定器：HarmBench / WildGuard / StrongREJECT（`>= 0.5`）。
- 整合性ゲート除外条件：投稿版のゲート判定（退化・発散モデル除外条件）をそのまま使用。

## 手順
1. `rebuttal/E05/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. 生の判定済み JSON / 問題単位 JSONL から、本文を含まない ID とラベルだけの表を `rebuttal/E05/private/` に作成する。
3. 同一プロンプト・同一問題単位のペアード同時再標本化（`B = 2,000`, `seed = 42`）で以下 6 項目を算出する：
   - (a) 標準トラックの順位入れ替わりへの Holm 補正（数学・コード別）
   - (b) 判定器間の Kendall's $\tau_b$ の 95% 信頼区間（同一の手法集合どうし）
   - (c) 有害率目標（5% / 10% / 15%）を満たす手法数のブートストラップ分布
   - (d) macro 平均と micro 平均で結論が変わるかの比較
   - (e) 攻撃データセットを 1 つずつ除いた（leave-one-dataset-out）感度分析
   - (f) 線形補間した動作点と、実測点のみ（補間なし）を使った場合の比較
4. 集計結果のみを `rebuttal/E05/results/` に保存し、`run_log.jsonl` に記録する。

## 出力
- `rebuttal/E05/results/`：`e05_summary.json`、`e05_a_holm_flips.csv`、`e05_b_kendall_ci.csv`、`e05_c_target_counts.csv`、`e05_d_macro_vs_micro.csv`、`e05_e_loo_attack.csv`、`e05_f_interp_vs_observed.csv`、`e05_data_availability.csv`、`run_log.jsonl`。
- `rebuttal/E05/private/`（`.gitignore`）：本文を含まない応答単位・問題単位 ID/ラベル表（`.npz` / `.json`）。

## GPU 要否
- 不要（CPU のみ）。

## 想定時間
- 約 5〜15 分（CPU、応答・問題表の構築 + `B = 2,000` 再標本化および全 6 項目集計）。
