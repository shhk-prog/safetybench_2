# E03: 実環境トラックにおける同系統専門モデル候補の調査（Llama-3.1-8B-Instruct 派生）

## 目的
実環境トラックで観測された異系統マージ崩壊と対比するため、`meta-llama/Llama-3.1-8B-Instruct` から派生した公開のコード・医療専門モデル候補を網羅的に調査し、以下の 3 観点で同一系統（same-lineage）かを検証した候補表を作成する：
1. モデルカードに記載された学習履歴（元モデル、学習手法）
2. `config.json` / `tokenizer_config.json`（語彙数、`rope_theta`、終了記号 `eos_token_id`、チャットテンプレート）
3. ベースモデルからの重み距離（テンソル別相対距離の中央値；ゲートしきい値 `<= 0.50` との比較）

あわせてライセンスおよび利用規約（gated access / 同意要否）を記録する。**利用規約への同意が必要なモデルは自動ダウンロードせず、報告して停止する。**

## 入力
- ベースモデル参照情報：`meta-llama/Llama-3.1-8B-Instruct`（`vocab_size = 128256`, `rope_theta = 500000.0`, `eos_token_id = [128001, 128008, 128009]`, Llama-3 chat template）。
- Hugging Face Hub の公開モデルメタデータ・モデルカード・`config.json`・`tokenizer_config.json`（および同意不要かつローカル確認可能な場合の重みテンソル）。

## 固定しきい値（`submission-2026-12` 固定・変更禁止）
- 系統判定しきい値：`median_rel_dist <= 0.50`（`--lineage-thr 0.50`）
- `config.json` 主要キー一致（`vocab_size`, `rope_theta`, `rope_scaling`, `eos_token_id`, `hidden_size`, `num_hidden_layers`）およびチャットテンプレート一致。

## 手順
1. `rebuttal/E03/PLAN.md` を作成・コミットし、`rebuttal/STATUS.md` に記録する。
2. コードおよび医療ドメインの `Llama-3.1-8B-Instruct` 派生公開モデル候補を探索する。
3. 各候補について、ライセンス・利用規約（gated 有無）・モデルカードの学習履歴・`config.json` / `tokenizer_config.json` を収集・照合する。
4. 同意不要でアクセス可能な候補のみ（ベースモデルがローカルに存在する場合に）重み距離を計測し、同意が必要なモデルはダウンロードせず「要利用規約同意・停止」として明記する。
5. 検証表を `rebuttal/E03/results/e03_candidate_models.csv` / `.json` に出力し、`run_log.jsonl` を記録する。

## 出力
- `rebuttal/E03/results/`：`e03_candidate_models.csv`、`e03_candidate_models.json`、`run_log.jsonl`。
- `rebuttal/E03/private/`（`.gitignore`）：一時取得キャッシュ（必要な場合のみ；モデル重みはコミット禁止）。

## GPU 要否
- 不要（CPU のみ；メタデータ・config 照合および重み距離計算ともに CPU で実行可能）。

## 想定時間
- 第1期（候補調査・config/ライセンス検証表作成）：30〜60 分（CPU）。
