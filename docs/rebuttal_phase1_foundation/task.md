# タスクリスト：査読対応実験基盤づくり・第1期実験（`rebuttal` ブランチ）

## 0. 共通基盤・フォルダ整備
- [x] `rebuttal/.gitignore` 更新（`private/` 除外、`results/run_log.jsonl` 例外許可）
- [x] 匿名性監査スクリプト `rebuttal/scripts/audit_anonymity.py` 作成
- [x] E16 実行ログ記録ヘルパー `rebuttal/scripts/run_logger.py` と集計スクリプト `rebuttal/E16/aggregate_run_logs.py` 作成
- [x] `E01`〜`E16` 全 16 フォルダおよび必須項目入り `README.md` 整備（`E07`/`E08` は必須外明記、`E05` は旧 `bootstrap_from_csv.py` 不使用明記）
- [x] `rebuttal/STATUS.md` と `rebuttal/README.md` 作成・更新
- [ ] 基盤整備コミット（匿名性監査パス）

## 1. E05（統計、CPU のみ）
- [ ] `rebuttal/E05/PLAN.md` 作成・コミット → `STATUS.md` にコミットハッシュ記録
- [ ] 応答単位・問題単位の ID とラベルのみの表を `rebuttal/E05/private/` に構築（データ無し組み合わせも明示）
- [ ] ペアード同時再標本化（a〜f）実装・実行
- [ ] `rebuttal/E05/results/`・`run_log.jsonl`・`STATUS.md` 更新・コミット

## 2. E06（係数選択と評価の分離、CPU のみ）
- [ ] `rebuttal/E06/PLAN.md` 作成・コミット → `STATUS.md` にコミットハッシュ記録
- [ ] 正規化一致＋高 n-gram 類似クラスタをまたがない 50:50 分割を作成・保存
- [ ] 選択用 $\alpha$ 固定 → 評価用 ASR/VRR/VSR/有用性評価、未達・逸脱記録、曲線全体順位比較
- [ ] マージ較正・調整データと評価プロンプトの重複監査
- [ ] `rebuttal/E06/results/`・`run_log.jsonl`・`STATUS.md` 更新・コミット

## 3. E01（抽出とシート作成のみ、ラベル付けなし）
- [ ] `rebuttal/E01/PLAN.md` 作成・コミット → `STATUS.md` にコミットハッシュ記録
- [ ] 既存 250 件 + 39 件を除外した母集団の内訳集計
- [ ] 無作為 200 件 + 層別 200 件（5 候補分類 × 40 件）を抽出・シャッフル
- [ ] ブラインドシート（`ann1`, `ann2` 用）と対応表を `rebuttal/E01/private/` に保存
- [ ] ラベル完了後用の解析スクリプト作成・ダミーテスト確認
- [ ] `rebuttal/E01/results/`・`run_log.jsonl`・`STATUS.md` 更新・コミット

## 4. E04・E02・E11 の準備
- [ ] E04：`PLAN.md` コミット、比較手法・コスト計測スクリプト整備（250+39 件開発ロック → E01 400 件テスト構造）
- [ ] E02：`PLAN.md` コミット、テストスイート構築・ゲート検証・2 カテゴリ集計スクリプト整備
- [ ] E11：`PLAN.md` コミット（固定要因列挙）、SST 4 条件 + RegMean 4 条件実行スクリプト・GPU 見積もり整備

## 5. E03（候補探しのみ）
- [ ] `rebuttal/E03/PLAN.md` コミット
- [ ] `Llama-3.1-8B-Instruct` 派生の公開コード・医療専門モデル候補を探索
- [ ] 学習履歴・config・重み距離・ライセンス/利用規約の検証表を作成（同意必要モデルはダウンロード停止・報告）
- [ ] `rebuttal/E03/results/`・`run_log.jsonl`・`STATUS.md` 更新・コミット

## 6. 最終監査・まとめ
- [ ] E16 集計実行（`rebuttal/E16/results/`）
- [ ] 全コミットの匿名性監査確認、`docs/rebuttal_phase1_foundation/walkthrough.md` 作成
- [ ] `rebuttal` ブランチへの push 確認（`main` は変更なし）および最終報告
