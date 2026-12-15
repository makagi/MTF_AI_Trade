# CS-16 (#212): Universal Scale-Relative Spectrum Portfolio Integration (`CONC-SCL-001` vs `CS-14`) & Blind MOR

- **Issue**: [#212](https://github.com/makagi/MTF_AI_Trade/issues/212) (`analysis/212-cs16-universal-spectrum-portfolio`)
- **Concept / Library**: `01_CONCEPTS/scale-relative-universal-model.md` (`CONC-SCL-001`), `src/scale_relative.py` (`mode="pooled"`, `sigma_mode="covariant"`, `scale_reg_by_pool=True`)
- **Upstream Knowledge**: `K-144..K-145` (`CS-14` #200), `K-146..K-147` (`CS-15` #208)
- **Evaluation Standard**: `SPEC-EVAL-001 v1.0.0`, `BTCUSD` Dev Universe (`2020-01-01..2026-03-31`, `1H N=54,767`, `1M N=3,284,343`), exact 1m MTM (`40bps` & `60bps`), `Final Holdout >= 2026-04-01 00:00Z` **100% SEALED** (`MOR` strictly `< 2025-05-01`), ZERO `SA_1DShield`, ZERO `4h_sa_flip`.
- **Verdict**: **`CONSTRAINED` (End-to-End Universal Viability & MDD Reduction Confirmed; 4×4 OOS B2..B6 Plateau Does Not Beat `CS14_P2_Base`)**

---

## 1. Purpose & Causal Universal Integration Design

Following `CS-15` (#208, `K-146..K-147`), `CS-16` implements end-to-end portfolio integration of `CONC-SCL-001` against clean `CS14_P1` and `CS14_P2` baselines (`0.40 C1_MC + 0.35 S1_MC + 0.25 R3_CS14`) with three pre-registered structural fixes:
1. **`Y_I5_macro_trend` instead of `Y_I5_eff_ratio`**: Replaces the scale-drifting raw efficiency target with the well-calibrated binary macro-trend persistence classifier (`CS-15`: `AUROC 0.6125, BS +3.10%, 7/7 5/5`).
2. **Non-Fractal Executable Band `k ∈ {4, 5, 6, 7, 8}` (`34h..233h`)**: Quarterly-expanding universal models (`min_bar=2880` / 120d warmup, `step=2160` / 90d refit, `mode="pooled"`) fit one weight-shared EVEN model per fold across `k ∈ {2..8}` and aggregate OOS predictions over `k ∈ {4..8}` (`>= 8x` friction margin).
3. **Continuous Online Causal Z-Scores (`_expanding_causal_z`, `min_samples=720`, `clip=±3.0`)**: Uses bounded continuous signals (`u_z_i3_hold`, `u_z_i4_rev`, `u_z_i4_exh`, `u_z_i4_haz`, `u_z_i5_trnd`, `u_z_s1_trend`, `u_z_s4_turb`) instead of `argmax` 5-state discrete switching.

Three tracks were evaluated:
- **Track A (`UnivFullReplace`)**: Replace legacy 4H fixed-32f `z_i3_hold`, `z_i4_rev`, `z_i4_exhaust`, `z_i5_eff` with universal `u_z_*` inside `R3`, `C1_MC`, and `S1_MC`.
- **Track B (`FullSpectrumSoft` Overlay)**: Keep `CS14_P1 / P2` fixed-32f controls and apply bounded soft overlay scaling via `u_z_s4_turb` damper, `u_z_i3_hold` quality factor, and `R3 u_z_s1_trend` boost.
- **Track C (`Hybrid5050`)**: 50/50 ensemble of legacy 4H `fixed32` and universal `u_z_*`.

---

## 2. Pooled vs LOSO Parity & Redundancy Diagnostics (`B2..B6`)

### 2.1 `mode="pooled"` vs `mode="loso"` Parity (`k ∈ {4..8}`, `B2..B6`)

| Target | LOSO Mean IC | Pooled Mean IC | LOSO AUROC | Pooled AUROC | Band `r` (Pearson) | Band `ρ` (Spearman) |
|---|---:|---:|---:|---:|---:|---:|
| `Y_I3_lvl_hold` | +0.15423 | +0.15507 | 0.58910 | 0.58959 | **0.99348** | **0.98982** |
| `Y_I4_exhaust` | +0.31604 | +0.31765 | 0.73995 | 0.74116 | **0.99632** | **0.99595** |
| `Y_I5_macro_trend` | +0.19609 | +0.19802 | 0.61949 | 0.62067 | **0.99387** | **0.99285** |

### 2.2 Causal Correlation vs Legacy 4H Fixed-32f (`4H` closed bars, `B2..B6`)

| Universal Z-Score | `f_z_i3_hold` | `f_z_i4_rev` | `f_z_i4_exh` | `f_z_i4_haz` | `f_z_i5_eff` |
|---|---:|---:|---:|---:|---:|
| `u_z_i3_hold` | **+0.7573** | -0.1637 | -0.5275 | -0.4385 | -0.1563 |
| `u_z_i4_rev` | -0.5230 | **-0.0325** | +0.3927 | +0.2453 | +0.2507 |
| `u_z_i4_exh` | -0.4606 | +0.2772 | **+0.8406** | +0.7073 | -0.0909 |
| `u_z_i4_haz` | -0.5691 | +0.1441 | +0.7177 | **+0.5552** | +0.0899 |
| `u_z_i5_trnd` | -0.3148 | -0.6032 | +0.0650 | -0.2739 | **+0.6007** |
| `u_z_s1_trend` | -0.2947 | -0.0405 | +0.4580 | +0.2846 | +0.0469 |
| `u_z_s4_turb` | -0.3931 | +0.4837 | +0.4012 | **+0.5224** | -0.1742 |

> **Key Structural Diagnosis**: While trade-level raw spectrum correlations reported in `CS-15` looked small (`|r| <= 0.25`), over all causal 4H bars `B2..B6` the universal executable-band proxies correlate strongly with fixed-32f counterparts (`u_z_i4_exh` vs `f_z_i4_exh` `r = +0.8406`; `u_z_i3_hold` `r = +0.7573`; `u_z_i5_trnd` `r = +0.6007`; `u_z_s4_turb` vs `f_z_i4_haz` `r = +0.5224`). Meanwhile, averaging `Y_I4_rev_near` over `34h..233h` decorrelates `u_z_i4_rev` from 4H-local `f_z_i4_rev` (`r = -0.0325`), explaining why 4H `R3` reversal timing drops in Track A.

---

## 3. Complete Performance Scorecard (`SPEC-EVAL-001` — 1m MTM, Full `75M B1..B6` & `OOS B2..B6`)

`BTC B&H Full = +851.91%`. All strategies verified to `align_err <= 8.53e-14`.

| Strategy | N | WR% | PF | Full Tot40% | Full Tot60% | 1m MDD% | Full Calmar | Long40% | Short40% | B26 Tot40% | B26 MDD% | B26 Calmar | B26 PosBlks | Boot p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CS14_R3_P1_Base` | 186 | 35.5% | 1.49 | +121.39% | +84.33% | -30.82% | 3.94 | +118.8% | +2.6% | +65.94% | -24.88% | 2.65 | 4/5 | 0.0570 |
| `CS14_R3_P2_Base` | 167 | 42.5% | 1.46 | +122.54% | +89.26% | -51.42% | 2.38 | +108.0% | +14.6% | +82.93% | -28.02% | 2.96 | 4/5 | 0.0695 |
| `CS14_P1_Base` | 324 | 40.1% | 2.19 | +201.51% | +186.86% | -39.57% | 5.09 | +203.8% | -2.3% | +96.35% | -29.78% | 3.24 | 4/5 | 0.0250 |
| `CS14_P2_Base` | 305 | 44.3% | 2.16 | +201.80% | +188.09% | -39.76% | 5.07 | +201.2% | +0.7% | +100.59% | -27.56% | 3.65 | 4/5 | 0.0260 |
| `CS16_A1_R3_Univ_P1` | 186 | 35.5% | 1.47 | +81.70% | +58.26% | -27.78% | 2.94 | +89.8% | -8.1% | +38.84% | -17.68% | 2.20 | 4/5 | 0.0615 |
| `CS16_A2_R3_Univ_P2` | 168 | 39.9% | 1.36 | +70.82% | +49.49% | -46.83% | 1.51 | +79.1% | -8.3% | +46.49% | -21.41% | 2.17 | 4/5 | 0.1199 |
| `CS16_A3_P1_UnivFullReplace` | 324 | 40.1% | **2.31** | +188.22% | +177.35% | -45.80% | 4.11 | +191.8% | -3.6% | +72.83% | -27.25% | 2.67 | 4/5 | 0.0280 |
| `CS16_A4_P2_UnivFullReplace` | 306 | 42.8% | **2.24** | +185.51% | +175.16% | -46.36% | 4.00 | +189.1% | -3.6% | +74.74% | **-26.69%** | 2.80 | 4/5 | 0.0305 |
| `CS16_B1_P2_TurbDamper` | 305 | 44.3% | 2.00 | +158.31% | +145.87% | **-35.15%** | 4.50 | +158.6% | -0.2% | +94.01% | **-25.69%** | **3.66** | 4/5 | 0.0250 |
| `CS16_B2_P2_I3HoldQuality` | 305 | 44.3% | **2.20** | +188.99% | +176.63% | **-36.79%** | **5.14** | +185.5% | **+3.5%** | **+100.76%** | -29.09% | 3.46 | 4/5 | 0.0255 |
| `CS16_B3_P2_FullSpectrumSoft` | 305 | 44.3% | 2.07 | +157.41% | +145.76% | **-35.08%** | 4.49 | +153.8% | **+3.6%** | +98.10% | -27.69% | 3.54 | 4/5 | 0.0230 |
| `CS16_B4_P1_FullSpectrumSoft` | 324 | 40.1% | 2.11 | +157.27% | +144.80% | **-32.72%** | 4.81 | +157.0% | **+0.3%** | +94.15% | -29.43% | 3.20 | 4/5 | 0.0230 |
| `CS16_C1_P1_Hybrid5050` | 324 | 39.8% | 2.27 | +199.42% | +186.70% | -44.62% | 4.47 | +204.3% | -4.9% | +84.69% | -29.62% | 2.86 | 4/5 | 0.0260 |
| `CS16_C2_P2_Hybrid5050` | 305 | 43.9% | 2.22 | +197.73% | +185.69% | -45.05% | 4.39 | +199.9% | -2.2% | +86.66% | -28.19% | 3.07 | 4/5 | 0.0300 |
| `CS16_C3_P2_Hybrid5050_SpecSoft` | 305 | 43.9% | 2.10 | +164.16% | +153.06% | **-35.08%** | 4.68 | +166.7% | -2.5% | +83.67% | -26.77% | 3.13 | 4/5 | 0.0300 |

### 3.1 Per-Block 1m MTM Net Returns (`B1..B6`, 40bps)

| Strategy | B1 Bull1 (`+540.2%`) | B2 Bear1 (`-63.8%`) | B3 ETF (`+326.8%`) | B4 Chop (`+33.5%`) | B5 Bull2 (`+15.8%`) | B6 Bear2 (`-37.7%`) |
|---|---:|---:|---:|---:|---:|---:|
| `CS14_P1_Base` | +105.17% | +14.81% | +66.89% | -6.47% | +8.11% | +13.02% |
| `CS14_P2_Base` | +101.21% | +12.66% | +69.55% | -5.25% | +8.72% | +14.91% |
| `CS16_A3_P1_UnivFullReplace` | **+115.40%** | +9.71% | +55.47% | -10.05% | +7.04% | +10.64% |
| `CS16_A4_P2_UnivFullReplace` | **+110.77%** | +8.01% | +57.24% | -9.52% | +7.28% | +11.72% |
| `CS16_B1_P2_TurbDamper` | +64.30% | +12.30% | +65.84% | **-4.97%** | +7.63% | +13.20% |
| `CS16_B2_P2_I3HoldQuality` | +88.23% | +12.34% | **+73.52%** | -9.31% | +8.34% | **+15.87%** |
| `CS16_B3_P2_FullSpectrumSoft` | +59.31% | +12.60% | +71.20% | -7.95% | +6.90% | +15.34% |
| `CS16_C2_P2_Hybrid5050` | +111.06% | +10.10% | +63.17% | -8.61% | +8.12% | +13.88% |
| `CS16_C3_P2_Hybrid5050_SpecSoft` | +80.49% | +10.24% | +61.39% | -7.79% | +6.99% | +12.84% |

---

## 4. 4×4 Geometric Sensitivity Plateau (`beta_turb × beta_i3`, `r3_beta_s1=0.10` on `CS14_P2`)

Comparison anchor: `CS14_P2_Base` (`Tot40 +201.80%`, `1m MDD -39.76%`, `Full Calmar 5.07`, `B26 Tot40 +100.59%`, `B26 MDD -27.56%`, `B26 Calmar 3.65`).

| `beta_turb` | `beta_i3` | Tot40% | Tot60% | Full MDD% | Full Calmar | B26 Tot40% | B26 MDD% | B26 Calmar | Beats P2 B26Cal? |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.08 | 0.06 | +179.63% | +166.97% | -36.00% | 4.99 | +99.13% | -27.69% | 3.58 | False |
| 0.08 | 0.12 | +175.44% | +163.29% | -35.96% | 4.88 | +99.55% | -28.35% | 3.51 | False |
| 0.08 | 0.18 | +171.69% | +160.02% | -35.91% | 4.78 | +100.18% | -29.13% | 3.44 | False |
| 0.08 | 0.24 | +167.52% | +156.25% | -36.10% | 4.64 | +99.73% | -30.03% | 3.32 | False |
| 0.14 | 0.06 | +167.34% | +155.02% | -35.49% | 4.71 | +97.38% | -27.17% | 3.58 | False |
| 0.14 | 0.12 | +164.24% | +152.40% | -35.45% | 4.63 | +98.37% | -27.87% | 3.53 | False |
| 0.14 | 0.18 | +161.50% | +150.08% | -35.41% | 4.56 | +99.20% | -28.81% | 3.44 | False |
| 0.14 | 0.24 | +157.97% | +146.91% | -35.60% | 4.44 | +98.77% | -29.69% | 3.33 | False |
| 0.20 | 0.06 | +155.92% | +143.94% | -35.03% | 4.45 | +95.34% | -26.80% | 3.56 | False |
| 0.20 | 0.12 | +153.83% | +142.34% | -35.00% | 4.39 | +96.81% | -27.71% | 3.49 | False |
| 0.20 | 0.18 | +151.98% | +140.86% | -34.97% | 4.35 | +98.06% | -28.72% | 3.41 | False |
| 0.20 | 0.24 | +149.10% | +138.30% | -35.16% | 4.24 | +98.02% | -29.69% | 3.30 | False |
| 0.26 | 0.06 | +145.64% | +133.97% | -34.62% | 4.21 | +93.36% | -26.44% | 3.53 | False |
| 0.26 | 0.12 | +144.34% | +133.12% | -34.60% | 4.17 | +95.21% | -27.51% | 3.46 | False |
| 0.26 | 0.18 | +143.16% | +132.27% | -34.58% | 4.14 | +96.80% | -28.59% | 3.39 | False |
| 0.26 | 0.24 | +140.91% | +130.31% | -34.77% | 4.05 | +97.02% | -29.63% | 3.27 | False |

- **16/16 cells** reduced Full 75M MDD (`-34.58%..-36.10%` vs `-39.76%`), confirming consistent drawdown compression.
- **0/16 cells** beat `CS14_P2_Base` `B26Cal` (`3.65`, grid max `3.58`), failing pre-registered `H2`'s `>= 12/16` plateau gate because `u_z_s4_turb` also dampens profitable volatile impulses in `B1` (`+101.21% -> +59..64%`) and adds partially redundant hazard dampening on top of `f_z_i4_haz`.

---

## 5. Hard Invariant Audits (`100% PASS`)

1. **Causality Shock (`>= 2024-06-01T00:00:00Z` × `1.45`)**:
   - All 8 universal causal z-score arrays (`u_z_*`): `max_abs_diff == 0.0` across all 38,712 pre-shock 1H bars.
   - All 15 portfolios (`exit_sec < 2024-06-01`): `max_diff == 0.0` (exact trade count, timestamps, sides, weights, returns).
2. **Exact Dual Log-Inversion Symmetry (`invert_ohlc_log_dual`)**:
   - All 8 `u_z_*` arrays: `max_abs_err = 3.502e-12` (`< 1e-10`).
   - All 5 audited portfolios (`CS14_P2_Base`, `CS16_A4_P2_UnivFullReplace`, `CS16_B3_P2_FullSpectrumSoft`, `CS16_C2_P2_Hybrid5050`, `CS16_C3_P2_Hybrid5050_SpecSoft`): `exact_flip = 5/5`, `max_weight_diff <= 1.2e-13`, `max_log_ret_diff == 0.0`. (Note: simple percentage return `e^d - 1` vs `1 - e^-d` is inherently asymmetric for large moves, so log-return parity is the exact mathematical invariant).

---

## 6. Blind Missed Opportunity Review (`MOR-212-01`, Discovery `< 2025-05-01`)

Conducted on `CS16_B1_P2_TurbDamper` (`seed=42`, `5 M1 + 3 C1 + 2 C2 = 10` blind cases) via independent blind `research` subagent (`Step 1` primary chart -> `Step 2` strictly causal `<= t` higher-order `SMA 377/610/987` & `30d range %` escalation on `unsure` cases `01, 02, 05, 08`):

- **Stage A Blind Accuracy**: **`8/10 (80.0%)`** (`Step 2` escalated cases: **`4/4 = 100.0%`**!)
- Hits: `01 (M1 +6.04 ATR)`, `02 (C1 -3.84% / -9.45 ATR avoided)`, `03 (C2 -0.26%)`, `04 (C1 -0.94%)`, `05 (C2 +3.36 ATR / -0.01%)`, `06 (M1 +6.82 ATR)`, `08 (M1 +4.68 ATR)`, `10 (M1 +4.92 ATR)`.
- Misses:
  - `Case 07 (M1 +13.46 ATR, +7.49%)`: Called `skip` in Step 1 on descending `SMA 34..233` staircase (`+0.82..+4.07 ATR`), while unseen rising `SMA 987` (`-3.43 ATR, Slope +0.0186`) anchored a tight `BB 2.17 ATR` coil that broke upward `+42h` later (which `CS16` itself captured 2 days later).
  - `Case 09 (C1 +0.37 ATR, -4.98%)`: Looked like a clean `SMA 21..233` PO pullback in Step 1, but hit unseen descending `SMA 610 (+0.26 ATR)` / `SMA 987 (+0.84 ATR)` overhead at `+15h`.
- **Candidate Hypotheses** (recorded in [`review/observations.yaml`](review/observations.yaml), strictly separated from `K-xxx`):
  - `MOR-212-H1`: Higher-Order `SMA 610/987` Ceiling vs Rising Macro Support Coil (`Case 09 C1` vs `Case 06/10/07 M1`).
  - `MOR-212-H2`: Escalation Step 2 Separates Low-Range Vacuum Reversions from 30d Extreme Overextension (`4/4 100%`).
  - `MOR-212-H3`: Compression-to-Coil Breakout Delay (`Case 07` staircase convergence atop rising `SMA 987`).

---

## 7. Diagnostics Plots

- [`plots/obs_cs16_portfolio_equity_and_blocks.png`](plots/obs_cs16_portfolio_equity_and_blocks.png)
- [`plots/obs_cs16_ablation_and_4x4_plateau.png`](plots/obs_cs16_ablation_and_4x4_plateau.png)
- [`plots/obs_cs16_universal_vs_fixed32_and_invariants.png`](plots/obs_cs16_universal_vs_fixed32_and_invariants.png)

---

## 8. Honest Verdict & Next Steps

- **H1 (Clean Replacement)**: **Constrained/Partial** — standalone universal portfolio achieves `Full Calmar 4.00–4.11`, higher `PF (2.24–2.31 vs 2.16–2.19)`, positive `60bps`, and strong `B1 (+115.4%)`, but trails `CS14_P1/P2` on `B26Cal (2.67/2.80 vs 3.24/3.65)` and `R3 Short` (`-8.1%/-8.3%`) because cross-scale averaging dilutes 4H-local `I4_rev` timing (`r = -0.03`).
- **H2 (Complementary Soft Overlay)**: **Constrained** — `CS16_B2_P2_I3HoldQuality` improves Full Calmar (`5.14 vs 5.07`) and `Short (+3.5%)` and `CS16_B1_P2_TurbDamper` tightens `1mDD (-35.15% vs -39.76%)` (`B26Cal 3.66`), and `16/16` plateau cells cut Full MDD, but `0/16` beat `CS14_P2_Base` `B26Cal (3.65)` due to signal redundancy (`r = 0.52..0.84`) and volatile-trend over-dampening.
- **Implication**: Future work targeting universal replacement or enhancement should test **sleeve-matched scale selection** (`k ∈ {4..5}` for 4H `R3`, `k ∈ {7..8}` for 1D `C1/S1`) rather than uniform `k=4..8` averaging, while keeping **`CS14_P1` / `CS14_P2`** (optionally alongside standalone `CS16_B2_I3HoldQuality` insights) as the uncompromised champion reference.
