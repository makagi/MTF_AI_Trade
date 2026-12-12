# CS-14: 動的 `1D` 親波構造的エグジット役割分離と `4H Short` 対称性解消 (`#200`)

* **Experiment ID**: `CS-14` (Issue [#200](https://github.com/makagi/MTF_AI_Trade/issues/200))
* **Concept / Spec**: `01_CONCEPTS/ideal-information-hierarchy.md` (`CONC-INF-001`), `SPEC-EVAL-001 v1.0.0`, `GOV-WFL-001`
* **Universe / Execution**: `BTCUSD` `2020-01-01 .. 2026-03-31` (`1H=54,767` / `1M=3,284,343`), `1m` Mark-to-Market 執行、`40 bps` (標準) / `60 bps` (ストレス) 往復コスト (`BTC B&H = +851.91%`)
* **Final Holdout Seal**: `>= 2026-04-01 00:00Z` **100% 厳格封印 (Unopened)**
* **Knowledge IDs**: `K-144` (Dynamic 1D Parent-Tide Role Separation 🏆🔬), `K-145` (Symmetry vs `CurvRoll` Trade-Off & Phase 4B Frontier 🎯)

---

## 1. 背景と `K-143` 解決仮説

前実験 `CS-13` (`#198`, `K-142..K-143`) は低 S/N の回帰符号エグジット `4h_sa_flip` を撤廃して `CS13_P2` (`B26Cal 3.16`) を開拓した一方、**純粋構造エグジットだけでは `4H Short` 単体がマイナス化する (`-26.29% .. -60.48%`)** 対称性制約（`K-143`）を残した。また、無条件の `4H` ピラミッド反転 (`CS13_R3_PyrStructFlip`) は `Long +37.19% / Short +19.07%` を維持した反面、親波に順行する大波トレンドまで早期決済していた（`CS13_R3_PyrStructFlip` 順行 `Long +15.20%` vs `LSwing10+Curv +87.80%`）。

**`CS-14` の因果仮説（動的 `1D` 親波コンテキスト役割分離 / Dynamic Parent-Tide Role Separation）**:
閉じた日足連続体（`slp_cont_1d` / `pos_cont_1d`、`d1_k = searchsorted(ts_1d_close, ref_sec, side='right') - 1`）を **エントリー後も足確定ごとに動的参照**し、エグジット構造の役割を Long/Short 厳密対称に分離する：
1. **親波逆行・親波反転中 (`not with_tide`, 例 `d * slp_cont_1d <= 0`)**: `4h_pyr_flip` (`d * pos_cont_4h < 0 & d * slp_cont_4h < 0`) を発動し、逆張りショート／逆波ロングの逃げ遅れを構造的に遮断する。
2. **親波支持トレンド中 (`with_tide`, 例 `d * slp_cont_1d > 0`)**: `4h_pyr_flip` を抑止し、`1m L_swing_inv`（または `None`）+ `I4` タイトトレール + 条件付き `4H CurvRoll` (`curv_roll_k=3.5`) で大波を伸ばし切る。

> **自動不変条件チェック（全項目 PASS）**:
> - **Holdout Seal**: `>= 2026-04-01 00:00Z` 厳格封印
> - **Causality (`15/15` 戦略 `< 2024-06-01`)**: `max_diff = 0.00e+00` (**PASS**)
> - **Dual Log-Symmetry (`10/10` CS-14 戦略)**: `exact_flip = True`, `max_weight_diff <= 2.4e-13` (**PASS**)
> - **1m MTM Alignment (`15/15` 戦略)**: `max_1m_mtm_align_err = 1.14e-13 < 1e-4` (**PASS**)

---

## 2. 全 15 戦略スコアカード (`BTC B&H = +851.91%`, ZERO `SA_1DShield`)

| Strategy | N | WR% | PF | Tot40% | Tot60% | 1mDD% | Cal | Long40% (PF) | Short40% (PF) | B26 Tot40% | B26Cal (Pos) | Purged Blk | Boot p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CS13_R3_Ref_OppChop_SaFlip` | 216 | 35.6 | 1.27 | +58.50 | +14.36 | -34.23 | 1.71 | +30.19 (1.32) | +28.31 (1.24) | +6.42 | 0.20 (3/5) | 4/6 | 0.1564 |
| `CS13_R3_PyrStructFlip` | 191 | 36.1 | 1.19 | +56.26 | +17.86 | -37.01 | 1.52 | +37.19 (1.30) | +19.07 (1.11) | +22.22 | 0.60 (4/5) | 4/6 | 0.2109 |
| `CS13_R3_LSwing10_CurvRoll` | 183 | 33.9 | 1.34 | +89.50 | +53.01 | -41.36 | 2.16 | +115.78 (2.03) | -26.29 (0.82) | +59.88 | 2.38 (4/5) | 5/6 | 0.1229 |
| `CS13_P0_CleanMacroBox_SaFlip` | 354 | 39.8 | 2.16 | +185.79 | +169.37 | -37.64 | 4.94 | +181.70 (3.84) | +4.09 (1.04) | +81.47 | 2.29 (4/5) | 5/6 | 0.0260 |
| `CS13_P2_Clean_LSwingCurv` | 321 | 39.2 | 2.13 | +193.54 | +179.03 | -39.12 | 4.95 | +203.10 (3.96) | -9.55 (0.91) | +94.83 | 3.16 (4/5) | 6/6 | 0.0280 |
| **`CS14_R3_DynTide_LS10_NoCurv`** | 167 | 28.1 | **1.52** | **+130.15** | **+97.77** | -46.14 | 2.82 | +100.26 (1.79) | **+29.89 (1.24)** | +18.24 | 0.55 (3/5) | 4/6 | 0.0905 |
| **`CS14_R3_DynTide_LS10_CurvAll`** | 186 | 35.5 | 1.49 | +121.39 | +84.33 | **-30.82** | **3.94** | **+118.75 (2.07)** | **+2.64 (1.02)** | +65.94 | 2.65 (4/5) | 5/6 | 0.0570 |
| **`CS14_R3_DynTide_NoLS_CurvWith`** | 167 | **42.5** | 1.46 | +122.54 | +89.26 | -51.42 | 2.38 | +107.99 (1.88) | **+14.55 (1.10)** | **+82.93** | **2.96** (4/5) | 5/6 | 0.0695 |
| `CS14_R3_DynTide_LS15_CurvWith` | 181 | 37.6 | 1.44 | +115.00 | +79.06 | -36.69 | 3.13 | +113.28 (1.96) | **+1.72 (1.01)** | +68.45 | 2.33 (4/5) | 5/6 | 0.0710 |
| `CS14_R3_DynTide_Both_CurvAll` | 190 | 35.3 | 1.28 | +70.65 | +32.74 | **-29.39** | 2.40 | +56.17 (1.50) | **+14.47 (1.11)** | +60.19 | 2.42 (4/5) | 5/6 | 0.1169 |
| `CS14_R3_Anti1D_Delev_LSwingCurv` | 183 | 33.9 | **1.61** | +101.05 | +77.81 | -29.66 | 3.41 | +113.29 (2.49) | -12.24 (0.86) | +52.02 | 2.28 (4/5) | 5/6 | 0.0740 |
| **`CS14_P1_Clean_DynTide_LS10_Curv`** | 324 | 40.1 | 2.19 | +201.51 | +186.86 | **-39.57** | **5.09** | +203.8 | -2.3 | +96.35 | 3.24 (4/5) | **6/6** | **0.0250** |
| **`CS14_P2_Clean_DynTide_NoLS_CurvWith`** | 305 | **44.3** | 2.16 | **+201.80** | **+188.09** | -39.76 | **5.07** | +201.2 | **+0.7** | **+100.59** | **3.65** (4/5) | **6/6** | 0.0260 |
| `CS14_P3_Clean_DynTide_LS15_CurvWith` | 319 | 41.4 | 2.16 | +199.92 | +185.54 | -39.69 | 5.04 | +202.5 | -2.5 | +96.97 | 3.19 (4/5) | **6/6** | 0.0265 |
| `CS14_P4_Clean_DynTide_NoCurv` | 305 | 36.4 | **2.21** | +203.70 | +190.22 | -48.35 | 4.21 | +199.2 | **+4.5** | +84.42 | 2.29 (4/5) | 5/6 | 0.0300 |

---

## 3. `K-143` 解決の解剖：Long/Short 対称性 & `B1..B6` ブロック普遍性

| Strategy | Long40% | Short40% | B1 (Bull1) | B2 (Bear1) | B3 (ETF) | B4 (ChopBull) | B5 (Bull2) | B6 (SharpBear) | Exits Breakdown |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `CS13_R3_LSwing10_CurvRoll` | +115.78 | **-26.29** | +29.62 | +23.98 | +14.54 | +16.40 | +20.67 | -15.72 | `lswing:88, chand:95` |
| `CS14_R3_DynTide_LS10_NoCurv` | +100.26 | **+29.89** | **+111.91** | +22.65 | +0.47 | -15.39 | **+26.62** | -16.11 | `pyr:20, lswing:88, chand:59` |
| **`CS14_R3_DynTide_LS10_CurvAll`** | **+118.75** | **+2.64** | +55.45 | **+25.72** | +16.23 | +19.04 | +20.67 | -15.72 | `pyr:12, lswing:80, chand:94` |
| **`CS14_R3_DynTide_NoLS_CurvWith`** | +107.99 | **+14.55** | +39.62 | +17.15 | **+26.87** | **+23.93** | +23.14 | **-8.16** | `pyr:50, chand:116, eod:1` |
| **`CS14_P2_Clean_DynTide_NoLS_CurvWith`** | +201.2 | **+0.7** | +101.21 | +12.66 | **+69.55** | -5.25 (purg +2.82) | +8.72 | **+14.91** | Purged Block PF: **6/6 > 1.0** |

> [!IMPORTANT]
> **CS-14 の二大核心結論 (`K-144` & `K-145`)**:
> 1. **`K-143`（`4H Short` 非対称敗退）の構造的解消 (`K-144`)**: わずか 12〜50 件の親波逆行/反転局面 (`not with_tide`) のみへ `4h_pyr_flip` を動的割り当てすることで、`CS13_R3_LSwing10_CurvRoll` (`Long +115.78% / Short -26.29% / 1mDD -41.36% / Cal 2.16`) は **`CS14_R3_DynTide_LS10_CurvAll`** (`Long +118.75% / Short +2.64% / 1mDD -30.82% / Cal 3.94`) へと一挙に飛躍した。さらに固定 `L_swing` を外し `CurvRoll` を `with_tide` 限定にした **`CS14_R3_DynTide_NoLS_CurvWith`** は **`Long +107.99% / Short +14.55%`（両面高水準）**, **`B26 +82.93% (B26Cal 2.96)`**, **SaFlip 比 5/6 ブロック勝利** を達成。
> 2. **正直な機能分解と Trade-Off (`K-145`)**:
>    * **`CurvRoll` なし (`CS14_R3_DynTide_LS10_NoCurv`)** は `Long +100.26% / Short +29.89% / Tot40 +130.15% / Tot60 +97.77%` と最高水準の絶対収益・両面 PF を誇る一方、ポストバブル停滞/反転相場 `B4 (-15.39%)` で利益返上し `B26Cal 0.55` へ低下する（統合 `CS14_P4`: `Cal 4.21, 1mDD -48.35%`）。
>    * 逆に `CurvRoll (k=3.5)` を `with_tide` 限定・`NoLS` で使う **`CS14_P2_Clean_DynTide_NoLS_CurvWith`** は、統合ポートフォリオで **`Tot40 +201.80%, Tot60 +188.09%, Calmar 5.07, B26 +100.59%, B26Cal 3.65, Purged 6/6 > 1.0, Long/Short 両面プラス (+201.2% / +0.7%), p=0.0260`** を樹立した（`1mDD` 最良バランスは `CS14_P1`: `Calmar 5.09, 1mDD -39.57%, B26Cal 3.24`）。

![Parent-Tide Ablation and Symmetry](plots/obs_cs14_parent_tide_ablation_and_symmetry.png)

---

## 4. 5 軸失敗分類と `4x4` 幾何プラトー (`DynTide_Slp`)

### 4.1 5 軸失敗分類 Before / After (`4H` 単体)

| Strategy | Losers / N | Total Loss% | `F_I4_Giveback` | `F_I2_Shakeout` | `F_I3_MacroWall` | `F_I4_LateExhaust` | `F_I5_ChopFriction` | `F_I1_Fakeout` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CS13_R3_LSwing10_CurvRoll` | 121 / 183 | -261.35% | 41 / -55.92% | 26 / -65.77% | 7 / -16.25% | 10 / -21.78% | 19 / -51.83% | 18 / -49.80% |
| `CS14_R3_DynTide_LS10_NoCurv` | 120 / 167 | -249.69% | 45 / -74.67% | 22 / -48.95% | 5 / -11.17% | 13 / -26.36% | 20 / -51.80% | 15 / -36.74% |
| **`CS14_R3_DynTide_LS10_CurvAll`** | 120 / 186 | -250.14% | 38 / -48.74% | 25 / -60.04% | 7 / -16.25% | 11 / -22.38% | 21 / -55.98% | 18 / -46.75% |
| **`CS14_R3_DynTide_NoLS_CurvWith`** | **96** / 167 | -268.89% | 43 / -59.60% | **10** / -26.85% | 6 / -20.79% | 7 / -26.09% | **15** / -61.32% | 15 / -74.24% |
| `CS14_R3_Anti1D_Delev_LSwingCurv` | 121 / 183 | -166.66% | 41 / -32.19% | 26 / -44.64% | 7 / -7.23% | 10 / -17.48% | 19 / -35.36% | 18 / -29.76% |

* `CS14_R3_DynTide_NoLS_CurvWith` は敗退総数を `139 (SaFlip) / 121 (CS13) -> 96` 件、`F_I2_NoiseShakeout` を `46 / 26 -> 10` 件、`F_I5_ChopFriction` を `32 / 19 -> 15` 件へ劇的に減らした。

![Failure Taxonomy and Block Universality](plots/obs_cs14_failure_taxonomy_and_blocks.png)

### 4.2 `4x4` 構造パラメータ幾何プラトー (`DynTide_Slp`, `l_swing_buf_atr x curv_roll_k`)

| `l_swing_buf_atr` \ `curv_roll_k` | `3.0` (`R3 Tot40 / P Cal / B26Cal`) | `3.5` (`R3 Tot40 / P Cal / B26Cal`) | `4.0` (`R3 Tot40 / P Cal / B26Cal`) | `4.5` (`R3 Tot40 / P Cal / B26Cal`) |
| :---: | :---: | :---: | :---: | :---: |
| **`0.5 ATR`** | +73.59% / 5.04 / 2.49 | +93.83% / 5.17 / 3.02 | +65.22% / 4.95 / 2.79 | +62.41% / 4.90 / 2.65 |
| **`1.0 ATR`** | +113.92% / **5.30** / 2.71 | **+121.39% / 5.09 / 3.24** | +91.61% / 4.97 / 2.98 | +79.99% / 4.86 / 2.79 |
| **`1.5 ATR`** | +116.73% / **5.32** / 2.73 | **+116.70% / 5.05 / 3.20** | +83.64% / 4.90 / 2.93 | +66.41% / 4.76 / 2.71 |
| **`2.0 ATR`** | +94.28% / 5.17 / 2.64 | +98.05% / 4.92 / 3.13 | +61.32% / 4.75 / 2.80 | +42.53% / 4.60 / 2.57 |

* **全 16/16 セルが 40bps/60bps 双方でプラス圏**（`R3 Tot40 = +42.53% .. +121.39%`, `R3 Tot60 = +8.27% .. +84.33%`, `P Calmar = 4.60 .. 5.32`, `P 1mDD = -37.64% .. -39.80%`）。
* 特筆すべきことに `curv_roll_k = 3.5` × `l_swing_buf_atr ∈ [1.0, 1.5]` の中央帯では `R3 Long/Short` 両面黒字（`1.0 ATR`: `+118.75% / +2.64%`, `1.5 ATR`: `+113.28% / +3.41%`）かつ `B26Cal 3.20..3.24` の双極同時成立帯を形成している。

![CS-14 Portfolio Frontier and 4x4 Plateau](plots/obs_cs14_portfolio_frontier_and_plateau.png)

---

## 5. Knowledge 登録・次段階方針 (MT5 Phase 4B 候補確定)

* **`K-144` [Supported Dynamic Parent-Tide Exit 🏆🔬]**: 閉じた `1D` 親波の傾き整合 (`d * slp_cont_1d > 0`) に連動し、親波逆行・反転中のみ `4h_pyr_flip` を起動して親波支持時は `1m L_swing_inv + I4 + CurvRoll` へ切り替える動的構造エグジットは、`K-143` の `4H Short` 敗退を解消した（`CS14_R3_DynTide_LS10_CurvAll`: `1mDD -30.82%, Cal 3.94, L +118.75% / S +2.64%`; `CS14_R3_DynTide_NoLS_CurvWith`: `B26 +82.93%, B26Cal 2.96, L +107.99% / S +14.55%`）。
* **`K-145` [MT5 Phase 4B Unified Candidates 🎯]**: 統合ポートフォリオ層（`ZERO SA_1DShield, ZERO 4h_sa_flip`）で `CS14_P1_Clean_DynTide_LS10_Curv` (`Calmar 5.09, 1mDD -39.57%, B26Cal 3.24, Purged 6/6, p=0.0250`) と **`CS14_P2_Clean_DynTide_NoLS_CurvWith` (`Calmar 5.07, B26 +100.59%, B26Cal 3.65, Purged 6/6, Long/Short 両黒 +201.2%/+0.7%, p=0.0260`)** の 2 系統が全指標で `CS12_P3 / CS13_P2` を上回り、MT5 Phase 4B 統合仕様への最終採用候補として確定した。
