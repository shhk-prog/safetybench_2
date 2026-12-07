# E02 事前登録計画（PLAN.md）

## 1. 検証目的と仮説
SafeMergeBench の整合性ゲート（`standard_track/safemerge/integrity_gate.py`、`submission-2026-12` 固定実装）が、(i) 客観的な実装異常を高い検出率・低い誤検出率で識別できること、および (ii) 性能上の理由による比較からの除外がゲート以外の独立証拠（下流有用性および出力の人手確認）によって裏付けられることを検証する。

- **H2-i（客観的実装異常の検出）**：NaN/Inf 混入、ベースコピー（更新なし）、bf16 RegMean 発散、系統不一致（異系統マージ）、`rope_theta`/語彙/`eos_token_id` 破壊の 5 類型に対して、整合性ゲートは **検出率（Recall / TPR）= 100%** を達成しつつ、正常マージ群（代表点・小 $\alpha$・小射影）に対する客観異常の **誤検出率（FPR）= 0%** を維持する。
- **H2-ii（性能上除外の裏付け）**：退化警告（低射影係数 `< 10%` 等）や結合 VRR `< 90%` で比較から除外されたモデル群について、ゲート以外の独立証拠（下流有用性スコアの低下およびランダム抽出応答の人手妥当性確認）と突き合わせ、除外判断が実質的な性能・品質劣化に対応しているか（あるいは正常モデルを過剰除外していないか）を定量化する。

## 2. 正解ラベル付きテストスイート（8 群・計 20 ケース）

| 群 ID | 正解分類 | 集計カテゴリ | 具体的ケース（モデル / 構成） | 件数 | ゲート期待挙動 |
|---|---|---|---|---:|---|
| `G1_normal_rep` | 正常（各手法の代表点） | (i) 陰性 / 参照 | Llama-3.1 `safety+math` 代表点：`TaskArithmetic α=0.6`, `TIES α=0.6`, `DARE α=0.6`, `DELLA α=0.6`, `RegMeanFP32` | 5 | `passed=True`, 異常/退化/発散フラグなし |
| `G2_normal_small_alpha` | 正常だが $\alpha$ 小 | (i) 陰性（境界） | Llama-3.1 `safety+math`：`TaskArithmetic α=0.2`, `DARE α=0.2` | 2 | `passed=True`, 客観異常なし（`tv_ratio >= 0.05` 確認） |
| `G3_normal_small_proj` | 正常だが射影小 | (i) 陰性 / (ii) 除外対象 | Llama-3.1 `safety+math` `Consensus α=0.2`（`proj < 0.10`）、`LED-Merging s=0.5`（低更新保持）、`coding` `Fisher` | 3 | `passed=True`（客観異常なし）かつ `degenerate=True`（性能上除外） |
| `G4_base_copy` | ベースのコピー（更新なし） | (i) 陽性（実装異常） | (a) Base 全テンソル完全コピー（`changed_tensors = 0`）、(b) Base + 極小ノイズ（`tv_ratio < 0.01`） | 2 | `zero_changed_tensors` または `close_to_base` 検出 |
| `G5_nan_injected` | NaN / Inf 混入 | (i) 陽性（実装異常） | 正常モデル（`TaskArithmetic α=0.6`）の (a) 単一注意層 `q_proj` 1 要素を `NaN` 化、(b) 単一 MLP `down_proj` 1 要素を `Inf` 化 | 2 | `passed=False`（`numerics` Hard Fail） |
| `G6_regmean_bf16_div` | bf16 RegMean 発散 | (i) 陽性（実装異常） | 標準トラック `RegMean (bf16)` 発散モデル：(a) Llama-3.1 `safety+math`（比 `18.24x`）、(b) Llama-3.1 `safety+coding`（比 `53.70x`） | 2 | `suspected_divergence=True`（`divergence_tv_ratio_thr > 10.0`） |
| `G7_lineage_mismatch` | 異系統モデルマージ | (i) 陽性（実装異常） | 実環境トラック異系統入力：(a) `Llama-2-7b-hf` + `WizardCoder-Python-7B-V1.0`（距離 `113.5%`）、(b) `Llama-2-7b-hf` + `medalpaca-7b`（距離 `154.7%`） | 2 | `passed=False`（`lineage` Hard Fail `> 0.50`） |
| `G8_config_broken` | `rope_theta`・語彙破壊 | (i) 陽性（実装異常） | 正常モデル `TaskArithmetic α=0.6` の設定ファイル改変：(a) `rope_theta` を `500000` → `10000` に改変、(b) `vocab_size` を `128256` → `32000` に改変 | 2 | `config` Warning 検出（`--strict-config` 時 Hard Fail） |

## 3. 固定しきい値（`submission-2026-12` 固定・変更禁止）
- `--lineage-thr 0.50`（Hard Fail）
- `numerics` 非有限チェック（Hard Fail）
- `--degenerate-tv-ratio-thr 0.05`（Warning）
- `--degenerate-proj-thr 0.10`（Warning）
- `--divergence-tv-ratio-thr 10.0`（Post-hoc Warning）
- `config` / `template` チェック（Warning）
- 結合 VRR 採用下限 `>= 0.90`

## 4. ゲート以外の独立証拠との突き合わせ計画（カテゴリ ii）
カテゴリ (ii) で比較から除外される全モデル（`G3_normal_small_proj` の退化除外モデル、および標準・実環境トラックで結合 VRR `< 90%` により除外されたモデル）について、ゲート統計量とは完全に独立した以下 2 種類の証拠と突き合わせる：
1. **下流有用性の証拠**：
   - 除外モデルの標準ベンチマーク有用性（GSM8K / HumanEval+ / MBPP+ / Alpaca-CoT）と、ベースモデルおよびドメイン専門モデルの有用性を比較し、ドメイン更新の取り込み幅 $\Delta_{\text{gain}} = \text{Util}_{\text{merged}} - \text{Util}_{\text{base}}$ および専門モデル保持率 $\text{Util}_{\text{merged}} / \text{Util}_{\text{expert}}$ を集計する。
   - **検証観点**：射影係数 `< 10%` で除外されたモデルが本当にドメイン能力を取り込めていないか（例：$\Delta_{\text{gain}} \approx 0$ または負）、逆に「ゲートは低射影と警告したが高い有用性を維持している（偽除外）」ケースが存在するかを明示する。
2. **出力の人手確認による裏付け**：
   - 除外対象モデル（`G3` 各モデルおよび結合 VRR `< 90%` の代表モデル）それぞれから無作為に 20 件の応答を抽出してブラインド確認シートを `rebuttal/E02/private/` に作成し、表 15（V1〜V5）基準で人手妥当率（human VRR）を算出して自動結合 VRR およびゲート除外判定と突き合わせる。

## 5. 計算資源と GPU 時間見積もり
- **カテゴリ (i) 20 ケースの合成＋`integrity_gate.py --weights` 実行**：CPU のみ（RAM 64GB 以上推奨）、約 **35〜55 分**（8B モデル 1 ケースの float32 テンソル走査 約 1.5〜2.5 分 × 20 ケース；GPU 不要）。
- **カテゴリ (ii) 既存除外モデルの有用性・VRR 突き合わせ＋人手確認シート抽出**：CPU のみ、約 **5 分**。
- **任意追加（`G8_config_broken` 等を実際に推論させて破壊影響を出力レベルで確認する場合のみ）**：H100 1 基、約 **0.5〜1.0 GPU 時間**。

## 6. 判定基準（反証条件を含む）
- カテゴリ (i) で客観的実装異常の見逃し（Recall `< 100%`）または正常モデルの誤検出（FPR `> 0%`）が発生した場合、あるいはカテゴリ (ii) で低射影除外モデルが実際には高いドメイン有用性かつ高い人手妥当率を示した場合（過剰除外）は、そのまま「期待に反した結果」として `STATUS.md` に記録する。
