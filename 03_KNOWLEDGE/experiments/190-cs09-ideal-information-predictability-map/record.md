# CS-09 (#190): Oracle 理想情報ターゲット ($\mathcal{I}_1^* .. \mathcal{I}_5^*$) & スケールフリー Purged WF 近似可能性マップ

- **Issue:** [#190](https://github.com/makagi/MTF_AI_Trade/issues/190)
- **Experiment ID:** `CS-09`
- **Date:** 2026-12-08
- **Concept Reference:** [01_CONCEPTS/ideal-information-hierarchy.md](../../01_CONCEPTS/ideal-information-hierarchy.md) (`CONC-INF-001`, [#188](https://github.com/makagi/MTF_AI_Trade/issues/188))
- **Knowledge IDs:** `K-134`, `K-135`
- **Status:** **Supported Predictability Hierarchy & Economic Risk/Hazard Lift (`I2* > I4* > I3* > I5* >> I1*`) 🔬🏆**
- **Cost & Evaluation Spec:** `SPEC-EVAL-001 v1.0.0` (`BTCUSD` `4H` グリッド `N = 13,692`, `2020-01-01 .. 2026-03-31`, Purge `>= 168h` = `42` 4Hバー + ZigZag 確定ラグ厳格パージ)。**Final Holdout (`>= 2026-04-01 00:00Z`) は 100% SEALED / 未開封・未評価**。

---

## 1. 研究目的：CONC-INF-001 の定量実証（「何が本当に近似できるか」の地図化）

`CONC-INF-001` で定義した 5 要素の理想状態ベクトル $(\mathcal{I}_1^*, \mathcal{I}_2^*, \mathcal{I}_3^*, \mathcal{I}_4^*, \mathcal{I}_5^*)$ について、単一固定期間（`233`, `987`, `720` 等）を一切含まない 5 つのスケールフリー特徴量ファミリー (`F1..F5`) が Purged Expanding Walk-Forward (`B2..B6`, OOS `N = 9,264` / 境界テスト `2,581`) 上で **各理想情報をどれだけ符号反転なく近似できるか**、および **その近似値が実ポートフォリオ (`CS8_P1`, `CS6_P3`) のトレード成績・MAE をどれだけ分離するか** を体系計測した。

---

## 2. Hard Invariants Audit (`SPEC-EVAL-001 v1.0.0`)

| Invariant Check | Scope | Observed | Requirement |
|---|---|---|---|
| **Holdout Seal** | `>= 2026-04-01 00:00Z` 非接触 | `1H=54,767 / 1M=3,284,343` (`< 2026-04-01`) | `100% SEALED` |
| **Strict Causality Shock** | OHLC `>= 2024-06-01 * 1.45` (5特徴ファミリー + 49 OOS 予測列) | `feature = 0.00e+00`, `oos_pred = 0.00e+00` | `== 0.0` |
| **Dual Log-Symmetry** | `invert_ohlc_log_dual`（特徴 + 8%/16% ZigZag ピボット + 9ターゲット + OOS 予測） | `zz_mismatch = 0`, `feat = 9.87e-11`, `target = 2.79e-12`, `pred = 3.07e-12` | `0 mismatches, < 1e-10` |

---

## 3. Oracle Predictability Map (`Purged Expanding WF B2..B6`)

### 3.1 `F_All_ScaleFree` 統合スコアカード & 最強単一ファミリー
| Oracle Target | 理想情報 | Kind | `N_OOS` | `OOS Spearman IC` | `OOS R² / AUROC` | `Brier Skill` | `Pos IC Blks` | 最強単一ファミリー (`IC`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `Y_I1_ret7d` | **$\mathcal{I}_1^*$ 方向リターン** | Reg (Odd) | 9,264 | `+0.0309` | `R² -0.0256` | — | `3/5` | `F1_Pyramid_Geom (+0.0353)` |
| `Y_I1_fp3_pm` | **$\mathcal{I}_1^*$ ±3ATR 先着勝敗** | Clf (Odd) | 9,264 | `+0.0290` | `AUROC 0.5167` | `-0.92%` | `1/5` | `F4_Phase_Osc (+0.0537)` |
| **`Y_I2_log_rv7d`** | **$\mathcal{I}_2^*$ 7d 実現レンジ (`log`)** | Reg (Even) | 9,264 | **`+0.4477`** | **`R² +0.1778`** | — | **`5/5`** | **`F2_Vol_Energy (+0.4757, R² +0.2068)`** |
| **`Y_I2_sym_mae7d`** | **$\mathcal{I}_2^*$ 両側振れ幅 (`Safe Floor`)** | Reg (Even) | 9,264 | **`+0.2067`** | **`R² +0.0498`** | — | **`5/5`** | `F2_Vol_Energy (+0.2080, R² +0.0583)` |
| **`Y_I3_lvl_hold`** | **$\mathcal{I}_3^*$ 境界保持 ±2ATR** | Clf (Even) | 2,581 | **`+0.2234`** | **`AUROC 0.6292`** | **`+4.60%`** | **`5/5`** | **`F1_Pyramid_Geom (+0.2256, AUC 0.6305)`** |
| **`Y_I4_rev_near`** | **$\mathcal{I}_4^*$ 8%ピボット接近 (`<=72h`)** | Clf (Even) | 9,217 | **`+0.2246`** | **`AUROC 0.6398`** | **`+5.23%`** | **`5/5`** | `F2_Vol_Energy (+0.2144, AUC 0.6335)` |
| **`Y_I4_exhaust`** | **$\mathcal{I}_4^*$ レッグ枯渇 (`rem < 25%`)** | Clf (Even) | 9,217 | **`+0.3182`** | **`AUROC 0.7585`** | **`+10.12%`** | **`5/5`** | **`F4_Phase_Osc (+0.2864, AUC 0.7326)`** |
| **`Y_I5_eff_ratio`** | **$\mathcal{I}_5^*$ 経路効率比 (7d)** | Reg (Even) | 9,264 | **`+0.1307`** | `R² -0.0098` | — | **`5/5`** | `F2_Vol_Energy (+0.1581, R² +0.0222)` |
| **`Y_I5_macro_trend`** | **$\mathcal{I}_5^*$ `>=4 ATR` 大波動発生** | Clf (Even) | 9,264 | **`+0.2024`** | **`AUROC 0.6229`** | **`+2.59%`** | **`5/5`** | **`F2_Vol_Energy (+0.2310, AUC 0.6402)`** |

![CS-09 Oracle Predictability Map](plots/obs_cs09_oracle_predictability_map.png)

### 3.2 ファミリー別貢献マトリクス (`OOS Spearman IC` 要約)
| Target | `F1_Pyramid` | `F2_VolEnergy` | `F3_BoundaryMem` | `F4_PhaseOsc` | `F5_AgeHazard` | `F_All_ScaleFree` |
|---|---:|---:|---:|---:|---:|---:|
| `Y_I1_ret7d` | `+0.0353` | — (Even) | `-0.0122` | `-0.0094` | `-0.0402` | `+0.0309` |
| `Y_I1_fp3_pm` | `+0.0345` | — (Even) | `+0.0314` | `+0.0537` | `+0.0141` | `+0.0290` |
| `Y_I2_log_rv7d` | **`+0.4052`** | **`+0.4757`** | `+0.1836` | `+0.0061` | `+0.1462` | **`+0.4477`** |
| `Y_I2_sym_mae7d` | `+0.1737` | **`+0.2080`** | `+0.1329` | `-0.0011` | `+0.0089` | **`+0.2067`** |
| `Y_I3_lvl_hold` | **`+0.2256`** | `+0.1341` | `+0.0776` | `+0.0341` | `+0.1471` | **`+0.2234`** |
| `Y_I4_rev_near` | `+0.1535` | **`+0.2144`** | `+0.0587` | `+0.0740` | `+0.0973` | **`+0.2246`** |
| `Y_I4_exhaust` | **`+0.2695`** | `+0.0770` | `+0.1831` | **`+0.2864`** | `+0.1986` | **`+0.3182`** |
| `Y_I5_eff_ratio` | `+0.1367` | `+0.1581` | `+0.0350` | `-0.0415` | `+0.0466` | `+0.1307` |
| `Y_I5_macro_trend` | `+0.1878` | **`+0.2310`** | `+0.0837` | `+0.0083` | `+0.0391` | **`+0.2024`** |

---

## 4. Economic Lift Audit on Real Portfolio Trades (`B2..B6` OOS)

`CS8_P1_Unified_C1_S1_SFR3Cont`（および基準 `CS6_P3`）の実トレードエントリー時点における因果 OOS 予測値（3分位比較：下位 1/3 `Lo` vs 上位 1/3 `Hi`）による実績損益・MAE 分離：

| OOS Oracle Proxy (`F_All`) | `N_trades` | `Lo` Net40% | `Hi` Net40% | **`Hi - Lo` Lift** | `Lo` MAE% | `Hi` MAE% | `IC(Net40)` | `IC(MAE)` | 解釈 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `I1_ret7d_hat` | 275 | -0.064% | +0.339% | +0.403% | -2.233% | -3.886% | -0.0303 | -0.2252 | `IC<0`・MAE 悪化（不安定） |
| `I2_sym_mae7d_hat` | 275 | -0.049% | +0.293% | +0.342% | -3.719% | -2.304% | +0.0581 | `+0.2537` | 高値期は安全箱確保で低MAE |
| **`I3_lvl_hold_hat`** *(境界接触群)* | 156 | **-0.077%** | **+0.564%** | **`+0.642%`** | -3.377% | -3.446% | +0.0606 | +0.0763 | **境界保持確率高いほど収益+0.64%** |
| **`I4_rev_near_hat`** *(<=72h 反転接近)* | 272 | **+0.424%** | **-0.194%** | **`-0.618%`** | **-1.468%** | **-4.959%** | **`-0.1154`** | **`-0.4639`** | **反転ハザード高で大幅赤字＆深MAE** |
| **`I4_exhaust_hat`** *(レッグ枯渇)* | 272 | **+0.334%** | **+0.131%** | `-0.204%` | **-1.806%** | **-4.455%** | **`-0.1518`** | **`-0.4054`** | 終盤追いのMAE悪化を強く警報 |
| **`I5_eff_ratio_hat`** *(経路効率)* | 275 | +0.108% | **+0.488%** | **`+0.380%`** | -3.716% | -2.212% | -0.0044 | `+0.2082` | 高効率局面で損益+0.38% & 低MAE |

（※ `CS6_P3` でも全く同様の結果を確認：`I3_lvl_hold_hat` `Lift +0.642%`, `I4_rev_near_hat` `Lo +0.424%, -1.468% MAE` vs `Hi -0.172%, -4.918% MAE`, `I5_eff_ratio_hat` `Lift +0.408%`。）

![CS-09 Block Stability & Economic Lift](plots/obs_cs09_block_stability_and_econ_lift.png)
![CS-09 Timeline Oracle vs Proxy](plots/obs_cs09_oracle_vs_proxy_timeline_cases.png)

---

## 5. Missed Opportunity Review (`MOR`) Scope Note (`GOV-WFL-001 §7`)

`CS-09` は `CONC-INF-001` に基づく Oracle 理想情報と特徴量ファミリー間の近似可能性定量監査（診断実験であり売買戦略ではない）であるため、`MOR`（4+ ATR 見逃しレビュー）の対象外とする。本実験の $\hat{\mathcal{I}}_3, \hat{\mathcal{I}}_4, \hat{\mathcal{I}}_5$ を次期戦略・サイジング層へ組み込む検証 (`CS-10`) の完了時に、実戦略ポートフォリオに対して `MOR` を実施する。

---

## 6. Conclusions (`K-134`, `K-135`) & Next Step (`CS-10`)

1. **`K-134`（理想情報 5 成分の近似可能性ヒエラルキー）**: 方向 ($\mathcal{I}_1^*$: `R² -0.026, Brier -0.92%`) を直接当てにいく行為は 5 ブロック横断で破綻する一方、偶対称の構造ターゲットは **5/5 全 OOS ブロック（2022–2026-03）で一貫して近似可能**:
   - **$\mathcal{I}_2^*$ (`7d` レンジ)**: `IC +0.448 (F2 +0.476)`, `R² +0.178..+0.207`
   - **$\mathcal{I}_4^*$ (いつ反転するか — 枯渇/接近)**: `Y_I4_exhaust` **`IC +0.318, AUROC 0.758, Brier +10.12%`**（`F4_Phase_Osc` 主導）／`Y_I4_rev_near` **`IC +0.225, AUROC 0.640, Brier +5.23%`**（`F2_Vol_Energy` 校正）
   - **$\mathcal{I}_3^*$ (どの水準で止まるか — 境界保持)**: `Y_I3_lvl_hold` **`IC +0.223, AUROC 0.629, Brier +4.60%`**（`F1_Pyramid_Geom` 主導）
   - **$\mathcal{I}_5^*$ (どの規模/効率か — 大波動発生)**: `Y_I5_macro_trend` **`IC +0.202, AUROC 0.623, Brier +2.59%`**
2. **`K-135`（実トレード上の経済的リフトと直結先）**: `CS8_P1 / CS6_P3` 上で実際に損益・MAE を劇的に分けたのは **$\hat{\mathcal{I}}_4$ 反転ハザード**（高ハザード群 `-0.194% / MAE -4.96%` vs 低ハザード群 `+0.424% / MAE -1.47%`）と **$\hat{\mathcal{I}}_3$ 境界保持確率**（`Lift +0.642%`）だった。
3. **次期推奨ステップ (`CS-10`)**: $\hat{\mathcal{I}}_1$（方向当て）をさらに追うのではなく、**「$\hat{\mathcal{I}}_4$ 反転ハザード高時の新規追随減量／早期トレール引き締め」＋「$\hat{\mathcal{I}}_3$ 境界保持確率による 4H スイング品質重み付け」** を `CS8_P1` に組み込んだ因果 Purged WF ポートフォリオ検証へ進む。
