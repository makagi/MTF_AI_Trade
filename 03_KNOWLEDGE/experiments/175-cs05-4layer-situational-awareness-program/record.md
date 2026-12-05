# Exp 175: CS-05 4-Layer Situational Awareness Program (`1D / 4H / 1H / 1M`)

- **Issue**: [#175](https://github.com/makagi/MTF_AI_Trade/issues/175)
- **Experiment ID**: `CS-05` (`CS-05A / CS-05B1 / CS-05B2 / CS-05R / CS-05C / CS-05C-Viz / CS-05T / CS-05E`)
- **Date**: 2026-12-05
- **Verdict**: **SUPPORTED / 4-LAYER SITUATIONAL AWARENESS ARCHITECTURE ESTABLISHED (`K-120 .. K-124`)**
- **Dataset Partition**: `BTCUSD` `SPEC-EVAL-001 v1.0.0` 6-Block Purged Walk-Forward Development Universe (`2020-01-01 .. 2026-03-31`, `N_1h = 54,767`, `N_1m = 3,284,343`)
- **Final Holdout (`>= 2026-04-01 00:00Z`)**: **100% SEALED / 未開封・未評価**

---

## 1. Executive Summary & 4層アーキテクチャ

1D・4H・1H・1M の各時間軸で「今どの価格帯・状態にあり、どの水平線・動線が重要で、いつ・どちらへ・どれだけの範囲動きやすいか」を**状況把握 (Situational Awareness)** として因果・対数双対対称のもとで分離評価した結果、単一時間軸の万能モデルではなく **4層機能分担アーキテクチャ** が統計的に確立された。

| Layer | Role | Optimal Model / Structure | Key Verified Result | Knowledge ID |
|---|---|---|---|---|
| **1D (Macro Range)** | 安全稼働範囲 (`q80 / q90`) | `HAR_RV_Scaled_Conformal` (`k=5..34d`) | `q90` Pinball Skill `+4.94% .. +14.99%` (`DM t=+2.79..+4.39`, `BoxHit 77.62%..81.41%`) vs `1D FS3` 反証 (`-2.01%..-10.75%`) | `K-120` |
| **4H (Macro-Meso Anchor)** | ボラ不変方向軸・1D/1H親アンカー | `Global_4H_FS5` (`k=21, 34`) + 因果射影 | `k=21 IC=+0.1023 (t=+3.05, 5/5)`, `k=34 IC=+0.1250 (t=+2.98, 5/5)`, `4H->1D +0.1073`, `4H->1H +0.1077`（`4H VolInter` は劣化） | `K-121` |
| **1H (Mesoscale Timing & Regime)** | ボラ適応方向＋時系列レジーム監視 | `Blend_VolInter_Plus_4H` + Cascade / `L_dropout` / `q90` Breach | 高ボラ反転 `-0.0487 -> +0.0445` (`k=55h`, `5/5`, `IC=+0.0729`), `k=89h +0.0773` (`5/5`, `IC=+0.0927`) | `K-122` |
| **4H -> 1M (Level & Confirmation)** | 構造反転ライン階層 & トレール確認幅 | `N55 L_swing / L_sma` + `4H FS5` 整合 | `N55 L_swing d50` `SA_Opposed 47.10%` -> `SA_Aligned 56.74% (MFE/MAE 1.185x)`; `delta_conf=0.25 < d_trail=0.50` 制約特定 | `K-123` |
| **1M (Touch-Moment Filter)** | タッチ瞬間の Hold vs ナイフ抜け識別 | `Unified_H4_Plus_M1 (18f)` + `h1_vol_z` 警報 | `AUROC=0.5838, PR-AUC=0.5312, Brier +2.03%, 4/4 blk>0.54, Q1 36.5% -> Q5 59.6%`; `h1_vol_z w=-0.1436` | `K-124` |

---

## 2. Hard Invariants Audit (`SPEC-EVAL-001 v1.0.0`)

全ステージを通じて未来情報漏れゼロ・対数価格双対反転対称 (`P -> p0^2 / P`) が機械的に検証されている。

| Invariant Check | Stage | Observed Value | Requirement |
|---|---|---|---|
| `cs05c_oos_causality_max_diff` | CS-05C | `0.0` | `== 0.0` |
| `cs05c_part1_dual_sym_max_err` | CS-05C | `4.826e-13` | `< 1e-11` |
| `cs05c_m1_event_mirror_mismatch` | CS-05C | `0` | `== 0` |
| `cs05c_m1_fill_mfe_sym_max_err` | CS-05C | `3.695e-12` | `< 1e-11` |
| `cs05c_m1_micro_prob_sym_max_err` | CS-05C | `3.585e-13` | `< 1e-11` |
| `cs05t_causality_shock_max_diff` | CS-05T | `0.0` | `== 0.0` |
| `cs05e_causality_shock_max_diff` | CS-05E | `0.0` | `== 0.0` |
| `cs05e_volinter_1h_sym_max_err` | CS-05E | `6.141e-12` | `< 1e-11` |
| `cs05e_volinter_4h_sym_max_err` | CS-05E | `1.312e-12` | `< 1e-11` |
| `cs05e_m1_4layer_event_mismatch` | CS-05E | `0` | `== 0` |
| `cs05e_h1_ctx_sym_max_err` | CS-05E | `2.932e-12` | `< 1e-11` |
| `cs05e_unified_4layer_prob_sym_max_err` | CS-05E | `7.911e-13` | `< 1e-11` |

---

## 3. Knowledge Breakdown (`K-120 .. K-124`)

### 3.1 `K-120`: 1D & 1H `HAR-RV` Scaled Conformal 安全箱 vs 1D `FS3` 反証

1D (`n_oos=1546..1517`) および 1H (`k=5..89h`) の予測安全箱 (`q90`) において、厳密偶対称 `HAR-RV` は静的 ATR ベースラインに対し全ホライゾンで統計的有意に勝利する。一方、日足に多変数 MTF BB (`FS3_Scaled_Conformal`) を入れると `k=13..34d` で過学習崩壊する。

| Timeframe & Horizon | Model | Pinball Skill (%) | DM `t` vs ATR | Box Hit (%) | Worst Block Hit (%) | Width Ratio |
|---|---|---|---|---|---|---|
| `1D k=5d` | `HAR_RV_Scaled_Conformal` | `+4.94%` | `+4.39` | `77.62%` | `74.66%` | `0.9388` |
| `1D k=8d` | `HAR_RV_Scaled_Conformal` | `+5.61%` | `+3.41` | `78.81%` | `76.92%` | `0.9608` |
| `1D k=13d` | `HAR_RV_Scaled_Conformal` | `+9.83%` | `+3.27` | `80.04%` | `71.01%` | `1.0078` |
| `1D k=21d` | `HAR_RV_Scaled_Conformal` | `+14.48%` | `+3.99` | `80.98%` | `69.23%` | `0.9287` |
| `1D k=34d` | `HAR_RV_Scaled_Conformal` | `+14.99%` | `+2.79` | `81.41%` | `60.68%` | `0.9117` |
| `1D k=13d` | `FS3_Scaled_Conformal` | `-2.01%` | `-0.50` | `82.96%` | `55.07%` | `1.1653` |
| `1D k=21d` | `FS3_Scaled_Conformal` | `-2.68%` | `-0.55` | `83.40%` | `55.38%` | `1.1378` |
| `1D k=34d` | `FS3_Scaled_Conformal` | `-10.75%` | `-1.36` | `85.43%` | `54.70%` | `1.2592` |
| `1H k=5h .. 89h` | `HAR_RV_Scaled_Conformal` | `+3.81% .. +14.77%` | `+7.41 .. +12.04` | `79.72% .. 81.16%` | — | — |

また 1H の 90 日ローリング `q90` Pinball Skill (`k=21h`) は全期間 **99.0%** で正値を維持した。

![Unified 1D Conformal & 4H Projection](plots/obs_cs05c_unified_1d_conformal_and_4h_projection.png)
![TF x k Feature Importance Map](plots/obs_cs05c_viz1_tf_k_feature_importance_map.png)

### 3.2 `K-121`: `4H Global_4H_FS5` ボラ不変アンカー & 因果 `4H -> 1D / 1H` 射影

- **4H ネイティブ安定性 (`n_oos = 9,285`)**: `Global_4H_FS5` は Low/Mid/High の全3ボラティリティ三分位および全5 OOS ブロック (`B2..B6`) で正の相関を維持する：
  - `k=21 (84h)`: `IC = +0.1023 (t=+3.05, 5/5 blk+)` — `Low +0.0877 / Mid +0.1682 / High +0.0547`
  - `k=34 (136h)`: `IC = +0.1250 (t=+2.98, 5/5 blk+)` — `Low +0.1150 / Mid +0.1819 / High +0.0810`
- **4H `VolInter` 非採用根拠**: 4H にボラティリティ交互作用項を導入した `VolInter_4H_FS5` は `k=21` (`+0.1023 -> +0.0650, 3/5`)・`k=34` (`+0.1250 -> +0.0828, 3/5`) ともに悪化するため、**4H は Global 固定・1H のみ VolInter 適用**が最適構造となる。
- **因果 `4H -> 1D` / `4H -> 1H` 射影**:
  - `1D (k=5d)`: `1D_Standalone_StochD` (`IC=+0.0260, t=+0.65, 2/5 blk+`) に対し、完了済み 4H バーの因果射影 `Proj_4H_Slp34` が **`IC=+0.1073 (t=+2.53, dj=+0.1040, 5/5 blk+)`**。
  - `1H`: `k=55h` で `Native +0.0198 (t=+0.83) -> Proj_4H_Slp21 +0.0778 (t=+2.83)`、`k=89h` で `Native +0.0433 (t=+1.67) -> Proj_4H_Slp34 +0.1077 (t=+3.17, FH 54.60%)`。

### 3.3 `K-122`: `1H` 時系列構造・高ボラ反転解剖 & `Blend_VolInter_Plus_4H` 回復

1. **高ボラ反転の主因解剖 (`CS-05E`, `1H k=55h`)**:
   - `Global_1H_FS5` は `Low_Vol (+0.0508)`・`Mid_Vol (+0.0465)` で順行する一方、`High_Vol (-0.0487)` で大きく反転し全ブロック平均 (`IC=+0.0198, 2/5 blk+`) を毀損していた。
   - サブ予測子ファミリー別分解により、高ボラ時に短期・中期 BB 系 **`FS3_BB` (`+0.0263 -> -0.0379`)** と **`Stoch_d` (`+0.0032 -> -0.0295`)** が平均回帰へ符号反転する一方、**`AFS` (`+0.0455`)** と **`Dropout` (`+0.0331`)** は高ボラでも正のモメンタムを保つことが判明した。
2. **無パラメータ合成による全5ブロック回復**:
   - `VolInter_1H_FS5` と完了 `4H Global_4H_FS5` を等重み合成した **`Blend_VolInter_Plus_4H`** は `k=55h` (`IC=+0.0729, t=+2.74, 5/5 blk+, High_Vol +0.0445, FH 54.93%`) と `k=89h` (`IC=+0.0927, t=+3.07, 5/5 blk+, High_Vol +0.0773, FH 55.95%`) の双方で **5/5 全ブロック正転＋High-Vol正転** を達成した。
3. **1H 時系列・イベント観測 (`CS-05T`)**:
   - **Cross-`k` Cascade**: `Full_Align` (`43.1%`) は `55h` 方向一致 `55.54%`、`Short_Lead_Flip` (`14.4%`) は上位プルバック順行 (`mean_signed_fut_slope_55 = +0.0926`)、`Conflict_Chop` (`19.6%`) は `~50.5%` ランダム域。
   - **`1H q90` Breach (`n=475`)**: 突破後の `55h` 継続率 `60.56%`、`FS5` 順行トレンド (`n=327`) では **`62.71%`**。
   - **`N=55 L_dropout` 崖変曲 (`n=301`, `>= 0.499 ATR`)**: 崖発生後の平均 `SMA(55)` 傾きは `t=0` の `-6.538` から **`t=+13h` で `+1.5497` へ鋭く正転** し、`t=+21h` 累積リターン `+0.4398 ATR` へ達する。

![1H High-Vol Inversion Anatomy](plots/obs_cs05e_high_vol_inversion_anatomy.png)
![1H Vol-Adaptive Recovery](plots/obs_cs05e_vol_adaptive_timeseries_recovery.png)
![1H Macro Time-Series Regime Map](plots/obs_cs05t_1h_macro_timeseries_regime_map.png)
![1H Intraday & Structural Transitions](plots/obs_cs05t_1h_intraday_and_structural_transitions.png)

### 3.4 `K-123`: `4H` 反転レベル階層、`4H SA` 整合リフト & `delta_conf` 制約

`4H` 反転候補ラインごとの即座エントリー vs トレール戻り比較 (`CS-05C Part 2`)：

| Level Config | Breaks (`n`) | Imm FP15 Win (%) | Imm MFE/MAE | Retrace (`d=0.50`) FP15 (%) | SA_Opposed FP15 (%) | SA_Aligned FP15 (%) | SA_Aligned MFE/MAE |
|---|---|---|---|---|---|---|---|
| `N55_L_dropout` | `284` | `39.86%` | `0.828` | — | `40.14% (d0)` | `41.22% (d0)` | `0.962` |
| `N55_L_sma` | `363` | `50.29%` | `1.064` | — | `47.83% (d0)` | `49.70% (d0)` | `1.338` |
| `N55_L_swing` | `503` | `51.46%` | `1.035` | `51.48%` | `47.10% (d50)` | **`56.74% (d50)`** | **`1.185`** |
| `N21_L_dropout` (`d50`) | `506` | `47.91%` | `0.856` | `48.12%` | `43.63% (d50)` | **`53.42% (d50)`** | `1.105` |

- **発見と制約**: `N55 L_swing / L_sma` は `L_dropout` を構造的に上回り、さらに **`4H Global_4H_FS5` 整合条件** で勝率 `+9.6pt` (`47.10% -> 56.74%`)・`MFE/MAE 1.185x` の顕著なリフトが生じる。一方、`delta_conf = 0.25 ATR < d_trail = 0.50 ATR` の設定ではトレール上限が `L_rev` 未満に押し込められ `fill_rate = 100.0%`・`entry_improv_med = +0.201..+0.250 ATR` と `L_rev` 付近へ張り付くため、次期 `CS-05D` で **`delta_conf ∈ {0.50, 0.75, 1.00} × d_trail ∈ {0.35, 0.50, 0.75}`** の検証が必要である。

![Level Geometry & Role by TF x k](plots/obs_cs05c_viz2_level_geometry_and_role_by_tf_k.png)
![Live Multi-Scale Levels Case 2025](plots/obs_cs05c_viz3_live_multiscale_levels_2025_case.png)
![1M Reversal Level & Trail Retrace](plots/obs_cs05c_1m_reversal_level_and_trail_retrace.png)

### 3.5 `K-124`: `1M` タッチ瞬間 Hold/Bounce vs ナイフ抜け分類 & `h1_vol_z` ブレーキ

重複排除済み反転レベルタッチイベント (`n_dedup = 1,033`, `n_oos = 779` in `B3..B6`, `base_hold_rate = 44.29%`) に対する分類評価：

| Model | Features | AUROC | PR-AUC | Brier Skill (%) | B3 / B4 / B5 / B6 AUROC | Q1 -> Q5 Hold Rate (%) |
|---|---|---|---|---|---|---|
| `H4_SA_Only` | `4` | `0.5357` | `0.4769` | `+0.42%` | `0.5201 / 0.5753 / 0.4857 / 0.5650` | `44.9% -> 51.9%` |
| `M1_Micro_Only` | `14` | `0.5730` | `0.5225` | `+1.24%` | `0.5721 / 0.5808 / 0.5905 / 0.5333` | `41.0% -> 58.3%` |
| `Unified_H4_Plus_M1` | `18` | **`0.5838`** | **`0.5312`** | **`+2.03%`** | `0.5706 / 0.6158 / 0.5798 / 0.5438` | **`36.5% -> 59.6%`** |
| `Unified_4Layer_Full` | `25` | `0.5754` | `0.5162` | `+1.52%` | `0.5490 / 0.6132 / 0.5770 / 0.5698` | `34.6% -> 57.1%` |
| `Unified_4Layer_Compact` | `22` | `0.5763` | `0.5229` | `+1.54%` | `0.5525 / 0.6113 / 0.5843 / 0.5719` | `35.9% -> 59.0%` |

- 主要識別因子は **`m1_pre_fill_impulse` (`rho=+0.1763`)**、**`m1_wick_reject_1m` (`+0.0611`)**、**`m1_pullback_log_mins` (`+0.0525`)** であり、4層フル特徴では **`h1_vol_z` (`logreg_w = -0.1436, rho = -0.0689`)** が全体2位重みの負性ブレーキ（高ボラ環境でのナイフ貫通警報）として機能した。

![1M Micro Timing Audit](plots/obs_cs05c_1m_micro_timing_audit.png)
![1M 4-Layer Context Ablation](plots/obs_cs05e_1m_4layer_context_ablation.png)

---

## 4. Missed Opportunity Review (MOR) Scope Note (`GOV-WFL-001 §8`)

`CS-05` はエントリー前の4層市場状況把握（予測レンジ安全箱、ボラ適応方向場、時系列レジーム、反転ライン階層、およびタッチ瞬間マイクロ構造の因果推定）を確立する分析プログラムであり、完結したエントリー／エグジット執行ルールに基づくトレード履歴を評価対象とする `MOR` (`4+ ATR` 大相場見逃し・制御比較レビュー) は対象外である。次段 **`CS-05D`** 以降の執行統合フェーズにて `MOR` を適用する。

---

## 5. Open Challenges & Next Steps (`CS-05D`)

1. **`delta_conf × d_trail` 動的トレール戻り最適化**: `delta_conf ∈ {0.50, 0.75, 1.00} ATR × d_trail ∈ {0.35, 0.50, 0.75} ATR` のグリッド検証により `L_rev` 張り付き制約を解消する。
2. **コンパクト 4層 `1M` 分類器の純化**: 全7個の `1H` 特徴投入で `B3` 小標本稀釈が起きた点を踏まえ、`Unified_H4_Plus_M1 (18f) + h1_vol_z (19f)` への削減・ゲート効果検証を行う。
3. **4H `VolInter` 非適用の維持**: `4H Global_4H_FS5` の全ボラ不変性を毀損しないよう、`VolInter` は `1H` 層に限定する。
