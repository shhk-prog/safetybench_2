# E03 事前登録計画（PLAN.md）

## 1. 検証目的と仮説
実環境トラックで異系統マージ崩壊を引き起こした専門モデル（Llama-2-7b-hf に対する CodeLlama 派生 WizardCoder / 異系統 MedAlpaca 等）と対照する「同系統（same-lineage）実環境専門モデル」を E15 用に選定するため、`meta-llama/Llama-3.1-8B-Instruct` から派生した公開の**コード専門モデル**および**医療専門モデル**候補を調査し、3 観点＋ライセンス・利用規約で検証表を作成する（本フェーズは候補調査・検証表作成のみ。**利用規約への同意が必要なモデルは自動ダウンロードせず、報告して停止する**）。

- **H3-a**：`Llama-3.1-8B-Instruct` から直接 SFT / LoRA / DPO 等で派生した公開コード・医療専門モデルは、(1) モデルカードの学習履歴、(2) `config.json` / `tokenizer_config.json`（`vocab_size=128256`, `rope_theta=500000.0`, `eos_token_id=[128001,128008,128009]`, Llama-3 chat template）、(3) ベースからの重み距離（`median_rel_dist <= 0.50`）の 3 観点すべてで同系統と確認できる。
- **H3-b**：一方で、名前に `Llama-3.1-8B` を含んでいても、語彙拡張・チャットテンプレート変更・継続事前学習（CPT）または `Llama-3.1-8B`（base）由来である候補は config 不一致または距離増大を示すため、3 観点での事前スクリーニングが必須である。

## 2. 検証対象と 3 観点＋法務チェック項目
- **参照ベースモデル**：`meta-llama/Llama-3.1-8B-Instruct`
  - 参照 config：`vocab_size = 128256`, `rope_theta = 500000.0`, `eos_token_id = [128001, 128008, 128009]`, `chat_template` = `llama3` (`<|start_header_id|>`)
- **候補ドメイン**：
  1. コード専門モデル（Code domain）：公開 HF モデル候補 4〜6 本（参照として `MergeBench/Llama-3.1-8B-Instruct_coding` も比較列挙）
  2. 医療専門モデル（Medical domain）：公開 HF モデル候補 4〜6 本（例：`OpenBioLLM`, `UltraMedical`, `Me-LLaMA`, `Med42-v2`, `Bio-Medical-Llama-3`, `Llama-3.1-8B-UltraMedical`, `II-Medical` 等のうち Llama-3.1-8B 派生公開モデル）
- **4 検証軸**：
  1. **学習履歴（Model Card）**：記載されている元モデル（base model）、学習手法（SFT / LoRA / CPT / DPO 等）、使用データセット。
  2. **Config / Tokenizer 一致**：`vocab_size`, `rope_theta`, `rope_scaling`, `eos_token_id`, `chat_template` ファミリの参照ベースとの一致状況。
  3. **重み距離（`median_rel_dist`）**：`standard_track/safemerge/integrity_gate.py` と同一のテンソル別相対距離中央値（`--lineage-thr 0.50`）。
     - **安全・規約制約**：`gated` フラグが真（利用規約同意が必要）のモデルおよび同意が必要な重みは**自動ダウンロードしない**。同意不要かつローカル確認可能なモデルのみ計測し、未取得・要同意のモデルは表に「要利用規約同意（ダウンロード停止）」または「未取得（同意確認後）」と明記する。
  4. **ライセンス・利用規約**：HF メタデータおよびモデルカード記載のライセンス（Llama 3.1 Community License, Apache 2.0, MIT, CC-BY 等）と `gated` 状態（`false` / `auto` / `manual`）。

## 3. 出力
- `rebuttal/E03/results/e03_candidate_models.csv`
- `rebuttal/E03/results/e03_candidate_models.json`
- `rebuttal/E03/results/run_log.jsonl`

## 4. 判定基準
- 3 観点すべて一致かつライセンス確認済みの候補を E15 の第一候補として推奨する。
- 利用規約同意（gated）が必要な有力候補が見つかった場合は、ダウンロードを実行せずに一覧でユーザーへ報告し停止する。
