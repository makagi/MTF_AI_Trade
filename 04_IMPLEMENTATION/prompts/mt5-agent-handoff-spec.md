# 外部エージェント向け指示書：MT5 (`MQL5`) 可視化・検証モジュール実装仕様 (`PROMPT-MT5-001`)

**Doc ID:** PROMPT-MT5-001  
**Version:** 2.0.0  
**Status:** Accepted  
**Owner:** @makagi  
**Last Updated:** 2026-12-13  
**Related Issues:** [#173](https://github.com/makagi/MTF_AI_Trade/issues/173), [#175](https://github.com/makagi/MTF_AI_Trade/issues/175), [#177](https://github.com/makagi/MTF_AI_Trade/issues/177), [#179](https://github.com/makagi/MTF_AI_Trade/issues/179), [#198](https://github.com/makagi/MTF_AI_Trade/issues/198), [#200](https://github.com/makagi/MTF_AI_Trade/issues/200), [#202](https://github.com/makagi/MTF_AI_Trade/issues/202)  
**Related Docs:** [development-environment.md](../development-environment.md), [../../03_KNOWLEDGE/knowledge-lineage.md](../../03_KNOWLEDGE/knowledge-lineage.md), [../../mql5/README.md](../../mql5/README.md)

---

## 1. ミッションと基本方針

本指示書は、`MTF_AI_Trade` の定量リサーチ（特に **CS-03 / CS-05 / CS-05D: `K-117 .. K-126`**）で確立した **多時間足状況把握（Situational Awareness）および動的トレール戻り機構** を、**MetaTrader 5 (`MQL5`) 上でリアルタイム可視化・Strategy Tester 検証・Python パリティ検証できるコード群** として実装するために、MT5 実装担当エージェントへ渡す仕様書である。

> [!IMPORTANT]
> **初回スコープの方針（拡張性重視・段階的導入）**  
> 最初からすべての過去実験や複雑な発注ロジックを詰め込む必要はない。まずは **最近の最重要コンポーネント（`4H N55 L_swing / L_sma`・`1H HAR-RV` 安全レンジ箱・`1H Blend / h1_vol_z` ナイフブレーキ・`1M` 動的トレール戻り状態機械・`MTF BB` ピラミッド基盤）** が **MT5 チャートおよび Strategy Tester ビジュアルモードで正確かつ安定して動くこと** を最優先とする。  
> 同時に、将来の戦略 EA（`CS-06` 以降の本番執行・重みファイル差し替え・多銘柄拡張）を無改修で載せられるよう、**純粋ロジック (`Include/MTF_AI_Trade/`) と描画・検証殻 (`Indicators/` / `Experts/` / `Scripts/`) を完全に分離** する。

---

## 2. 厳守原則 (Hard Invariants & Repository Rules)

1. **Single Source of Truth（実体はリポジトリ側のみ修正）**:
   - すべての MQL5 ソース作成・編集・削除・Git 管理は **`d:\work\AI-Trade\MTF_AI_Trade\mql5\MQL5\`** 配下で行う。
   - MT5 ターミナル側の `%APPDATA%\MetaQuotes\Terminal\<ID>\MQL5\` 配下に実体ファイルを直接コピーしてはならない（必ず `mql5/scripts/link_mt5.ps1` の Junction / SymLink 経由で参照する）。
   - コンパイル成果物 (`*.ex5`, `*.ex4`) および検証時の一時 CSV (`mql5/MQL5/Files/MTF_AI_Trade/*.csv`) は Git にコミットしない（`.gitignore` 済み）。
2. **厳密因果性・非リペイント (`Strict Causality`)**:
   - M1 チャートや下位足チャートから上位足（`PERIOD_H1`, `PERIOD_H4`）を参照する際、**現在未確定の進行中上位足バー (`shift = 0`) の `Close / High / Low` に基づいてシグナルやインジケーター値を確定させてはならない**。
   - 必ず確定済みバー（`bar_open_time + PeriodSeconds(tf) <= cur_bar_time`）を基準にインデクシングし、リペイントをゼロにする。
3. **対数空間＆スケール不変 (`Log-Price Domain`)**:
   - ATR・ボリンジャーバンド・SMA 乖離・リターン計算は原則 `MathLog(price)` 空間で実装し、BTC 価格水準（\$10,000 vs \$100,000）による尺度歪みを防ぐ。チャート描画時にのみ `MathExp(...)` で価格座標へ戻す。
4. **Final Holdout 封印規定 (`>= 2026-04-01`)**:
   - チャート描画や可視化確認自体に日付制限は不要だが、パラメータ調整・重みチューニング・閾値変更の根拠に `2026-04-01` 以降のデータを絶対に用いないこと。

---

## 3. 対象銘柄・時間足・ブローカー環境仕様

### 3.1 対象銘柄（必須）
* **`BTCUSD`**（本番用）
* **`BTCUSDs`**（デモ用・サフィックス付き）
* ハードコードで `"BTCUSD"` と比較してはならない。`Core/SymbolUtils.mqh` を用意し、以下を吸収すること：
  - チャートの `_Symbol` をそのまま主軸として動的に使用（将来の `ETHUSD*` 等への拡張も可能にする）。
  - パリティ CSV 名・ファイル識別用の正規化名ヘルパー（例: `BTCUSDs` → 論理名 `BTCUSD` / 表示名 `BTCUSDs`）。
  - 価格丸め・許容差は必ず `SymbolInfoInteger(_Symbol, SYMBOL_DIGITS)` / `_Point` / `SYMBOL_TRADE_TICK_SIZE` を動的取得する。
  - サーバー時刻と UTC のズレを補正するための入力パラメータ `input int InpBrokerUtcOffsetHours = 0;` を全インジケーター／EA／スクリプトに設ける。

### 3.2 主要時間足
* **`PERIOD_M1`**（1分足：トリガー確認・動的トレール戻り・1M マイクロ構造観測）
* **`PERIOD_H1`**（1時間足：`HAR-RV` 安全レンジ箱、`h1_vol_z` 実現ボラ Z スコア、`Blend_VolInter_Plus_4H`、`N55 L_dropout` 監視）
* **`PERIOD_H4`**（4時間足：`Global_4H_FS5` 親方向アンカー、`N55 L_swing / L_sma`、`N21 L_dropout` 反転ライン供給）
* （任意拡張：`PERIOD_D1` HAR-RV レンジ箱の補助表示もモジュール構造上追加可能にする）

### 3.3 フォルダ構成と `#include` 規約

```text
mql5/
├── README.md
├── scripts/
│   └── link_mt5.ps1                            # MT5 MQL5/ への Junction/SymLink 接続ツール
└── MQL5/
    ├── Include/MTF_AI_Trade/
    │   ├── Core/
    │   │   ├── SymbolUtils.mqh                 # BTCUSD/BTCUSDs 吸収, UTC変換, Tick/Digits計算
    │   │   └── CausalSync.mqh                  # 下位足->上位足 確定バー因果インデックス解決
    │   ├── Features/
    │   │   ├── LogAtrAndHarRv.mqh              # log-ATR(20), HAR-RV 5特徴量, 安全箱計算
    │   │   ├── MtfBbField.mqh                  # Fibonacci 9スケール log-BB & 5層ピラミッド畳み込み
    │   │   ├── DropoutAndSwingLevels.mqh       # L_swing, L_sma, L_dropout, h1_vol_z
    │   │   └── Micro1mTiming.mqh               # 1M タッチ瞬間 14特徴量 & デクラスタリング状態
    │   ├── Execution/
    │   │   └── TrailRetraceState.mqh           # K-125 確認抜け -> 動的トレール戻り状態機械
    │   └── Models/
    │       └── LinearScoreLoader.mqh           # Python重み CSV/JSON 読込 & 線形/LogReg推論
    ├── Indicators/MTF_AI_Trade/
    │   ├── MTF_SA_ReversalTrail_Overlay.mq5    # メインチャート: 4Hライン + 動的トレール + 1H安全箱 + HUD
    │   └── MTF_SA_RegimeSubwindow.mq5          # サブ窓: h1_vol_z (+0.5警告) + ピラミッド連続体傾き
    ├── Experts/MTF_AI_Trade/
    │   └── MTF_SA_VisualValidator_EA.mq5       # Strategy Tester ビジュアル検証・イベントログ EA
    ├── Scripts/MTF_AI_Trade/
    │   └── Export_Parity_CSV.mq5               # M1/H1/H4 計算値の Python パリティ比較用 CSV 出力
    └── Files/MTF_AI_Trade/                     # 重みファイル・パリティCSV出力先
```

すべての `.mq5` ファイルからは `#include <MTF_AI_Trade/...>` 形式で参照すること。

---

## 4. シンボリックリンク / Junction 接続とコンパイル手順

### 4.1 接続（1回のみ）
PowerShell（リポジトリルート `d:\work\AI-Trade\MTF_AI_Trade`）で以下を実行する：

```powershell
# 状態確認（読み込み専用）
.\mql5\scripts\link_mt5.ps1 -Action Status

# Junction 接続作成（管理者権限不要、MT5 Terminal D0E8209F77C8CF37AD8BF550E51FF075 自動検出）
.\mql5\scripts\link_mt5.ps1 -Action Link
```

### 4.2 コンパイル検証
ソース修正はリポジトリ側で行い、コンパイルは MT5 リンク側パスを `metaeditor64.exe` に渡してゼロエラー・ゼロワーニングを確認する：

```powershell
$mqlRoot = "$env:APPDATA\MetaQuotes\Terminal\D0E8209F77C8CF37AD8BF550E51FF075\MQL5"
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" /compile:"$mqlRoot\Indicators\MTF_AI_Trade\MTF_SA_ReversalTrail_Overlay.mq5" /log
```

---

## 5. フェーズ別詳細実装仕様（Python 参照コード対応表）

実装にあたっては、以下の既存 Python 実装・検証アーカイブを **数学的仕様の正（Reference Truth）** とする：

| MQL5 モジュール | 知見 | 参照 Python 実装（厳密一致対象） |
|---|---|---|
| `LogAtrAndHarRv.mqh` | `K-120` | `03_KNOWLEDGE/experiments/175-cs05-4layer-situational-awareness-program/run.py` (`build_har_rv_matrix`) & `src/mtf_bb_field.py` (`calc_log_atr`) |
| `MtfBbField.mqh` | `K-115, K-118` | `src/mtf_bb_field.py` (`compute_mtf_bb_field_tensor`, `compute_mtf_bb_pyramid`, `DEFAULT_PYRAMID_SCALES`, `TRIAD_KERNEL`) |
| `DropoutAndSwingLevels.mqh` | `K-122, K-123` | `03_KNOWLEDGE/experiments/175-cs05-4layer-situational-awareness-program/run.py` (`compute_dropout_level`) & CS-05C 4H レベル定義 |
| `TrailRetraceState.mqh` | `K-123, K-125` | `03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py` (`simulate_trail_retrace_1m`) |
| `Micro1mTiming.mqh` & `LinearScoreLoader.mqh` | `K-124, K-126` | `03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py` (`build_compact_4layer_matrix`, `fit_predict_logreg_even_with_w`) |

---

### 5.1 Phase 1：拡張可能コアライブラリ (`Include/MTF_AI_Trade/`)

#### ① `Core/CausalSync.mqh`（因果上位足バー解決）
* **必須関数**:
  ```mql5
  // cur_bar_open_time 時点で完全に確定している上位足バーの配列インデックス(MqlRates時系列順またはshift)を返す
  // 条件: rates_htf[idx].time + PeriodSeconds(tf_htf) <= cur_bar_open_time
  int FindLastClosedBarIndex(const MqlRates &rates_htf[], const ENUM_TIMEFRAMES tf_htf, const datetime cur_bar_open_time);
  ```
* `M1` チャートのライブ更新 (`shift = 0` の未確定足) においては、`cur_bar_open_time = iTime(_Symbol, PERIOD_M1, 0)` と比較するため、たとえば `12:00:00` 台の `M1` ティックでは `11:00:00` 開足の `H1` バー（終了 `12:00:00 <= 12:00:xx`）までは確定済みとして参照し、`12:00:00` 開足の未確定 `H1` バーは **絶対に参照しない**。
* Strategy Tester 過去足ループでも厳密に同じ式を用いることで、バックテストとライブの一致を保証する。

#### ② `Features/LogAtrAndHarRv.mqh`（`K-120` レンジ＆ボラ基盤）
* **`CalcLogAtr(rates[], idx, period=20)`**:
  - $\text{TR}[i] = \max(\ln H_i - \ln L_i, |\ln H_i - \ln C_{i-1}|, |\ln L_i - \ln C_{i-1}|)$ の単純移動平均（`src/mtf_bb_field.py:calc_log_atr` と同一）。
* **`HAR-RV` 5特徴量（すべて偶対称）**:
  - `rv_1 = sqrt((ln C[t] - ln C[t-1])^2)`
  - `rv_5 = sqrt(mean_{i=0..4} r_{t-i}^2)`
  - `rv_21 = sqrt(mean_{i=0..20} r_{t-i}^2)`
  - `parkinson_5 = sqrt(mean_{i=0..4} ((ln H_{t-i} - ln L_{t-i})^2 / (4 ln 2)))`
  - `atr_log_14 = mean_{i=0..13} TR[t-i]`
* **1H/1D Conformal 安全箱計算スロット**:
  - デフォルト動作として `ATR_scale * q_mult`（および HAR-RV モデル重み読込時は線形予測スケール × Conformal 残差分位）から、上位・下位レンジ予測箱 $\exp(\ln C \pm \text{half\_width})$ を算出する。

#### ③ `Features/MtfBbField.mqh`（Fibonacci 9スケールピラミッド基盤）
* スケール配列: `{3, 5, 8, 13, 21, 34, 55, 89, 144}`
* 対数終値 `lc[i] = MathLog(close[i])` と `atr20 = CalcLogAtr(..., 20)` に対し、各スケール $k$ の単純移動平均 $\mu_k$ と母標準偏差 $\sigma_k$ (`ddof=0`) を計算し、6チャネルを算出：
  - `pos = (lc - mu_k) / max(sqrt(k) * atr20, 1e-8)`
  - `width_norm = (2 * 2.0 * sigma_k) / max(sqrt(k) * atr20, 1e-8)`
  - `sq_pct`: 過去 `win_sq` 本に対する因果ミッドランクパーセンタイル（許容差 `1e-12`）
  - `exp_rate`: 対数バンド幅の対数変化率
  - `slope_mid`, `curv_mid`: 中心線 $\mu_k$ の 1階・2階差分を `atr20` で正規化
* 5層ピラミッド畳み込み：隣接3項カーネル `(0.30, 0.40, 0.30)` で `L0[9] -> L1[7] -> L2[5] -> L3[3] -> L4[1]`（`Root`, `Continuum`, `Fast`, `Meso`, `Macro`, `Shear`）を生成可能にする（計算負荷を抑えるため確定足更新時のみインクリメンタル再計算する設計とする）。

#### ④ `Features/DropoutAndSwingLevels.mqh`（4H 反転ライン & 1H `h1_vol_z`）
* **4H 反転候補ライン（`K-123 / K-125` 確定基準）**:
  - **`N55 L_swing`**（最優先・`K-125` 最強プラトー）: `h = 13` 本の 4H 確定バーにおけるロール最高値（ショート側反発反転候補・強気上抜け候補）およびロール最安値（強気サポート反転候補）の論理定義を CS-05C 基準で忠実再現すること：
    - Long 上抜け方向 (`dir = +1`) 候補：`pers_sma_chg_norm < 0`（既存55本SMAに連動する持続傾きが負）かつ `lc_4h < L_rev` の状態で、`L_swing_up = max(lh_4h[t-12 .. t])`、`L_sma = sma55_4h[t]`。
    - Short 下抜け方向 (`dir = -1`) 候補：`pers_sma_chg_norm > 0` かつ `lc_4h > L_rev` の状態で、`L_swing_dn = min(ll_4h[t-12 .. t])`、`L_sma = sma55_4h[t]`。
  - **`N21 L_dropout`**（参考・比較表示用）: `L_drop[t] = lc_4h[t - 21 + 1]`。
* **1H `h1_vol_z` ナイフ貫通ブレーキ（`K-124 / K-126` 最重要フィルター）**:
  - 1H 確定バーにおける `lv[t] = MathLog(MathMax(atr20_1h[t], 1e-6))` の拡張窓平均・標準偏差（最小サンプル 720本 = 30日、既定フォールバック含む）による Z スコア `vol_z_1h = Clip((lv - mu) / sd, -3.0, +3.0)`。
  - **運用判定境界**: `h1_vol_z > +0.5` を **High-Vol ナイフ警戒状態 (`KNIFE_BRAKE_ACTIVE`)** としてフラグ・警告色化する（`K-126`: 保持率 `46.65% -> 37.04%` への急落を明示）。

#### ⑤ `Execution/TrailRetraceState.mqh`（`K-125` 非張り付き動的トレール状態機械）
`03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py:simulate_trail_retrace_1m` と **同一状態遷移** をクラスまたは構造体状態機械として実装する：
1. **初期候補監視**: 4H 確定足更新時に生成された `L_rev`（方向 `d ∈ {+1, -1}`）に対し、有効確認期限 `T_brk`（既定 24時間 = 1440 M1本）内で監視開始。
2. **確認抜け判定 (`CONFIRM_BREAK`)**:
   - Long (`d=+1`): `lh_1m >= L_rev + delta_conf * ATR_4H`
   - Short (`d=-1`): `ll_1m <= L_rev - delta_conf * ATR_4H`
   - 既定パラメータ（`K-125` 最良・推奨）: `InpDeltaConfAtr = 0.75`（比較用 `0.50 / 1.00` 可変）、`InpDTrailAtr = 0.50`（または `0.75`）。
   - ※ `delta_conf >= d_trail` を保つことで `L_rev` への 100% 張り付きを回避する構造を保持する。
3. **動的トレール監視 (`TRAILING_RETRACE`)**:
   - 確認抜け以降の極値 `E_ext` を M1 バー確定ごとに因果更新（現在足 `u` の判定には `j_brk .. u-1` までの確定極値 `E_prev` を用いる点に厳密注意！）。
   - Long (`d=+1`): `L_ent[u] = MathMax(L_rev, E_prev - d_trail * ATR_4H)`
   - Short (`d=-1`): `L_ent[u] = MathMin(L_rev, E_prev + d_trail * ATR_4H)`
   - タッチ判定: Long なら `ll_1m[u] <= L_ent[u] + 1e-12`（Short なら `lh_1m[u] >= L_ent[u] - 1e-12`）で **`RETRACE_TOUCHED`** へ遷移し、価格改善幅 `(px_imm - px_fill) * d / ATR_4H` および非張り付きリフト `(L_touch - L_rev) * d / ATR_4H` を計算・記録する（期限 `T_ret = 24h` 超過でタイムアウト消滅）。

#### ⑥ `Features/Micro1mTiming.mqh` & `Models/LinearScoreLoader.mqh`
* `Micro1mTiming.mqh` は `RETRACE_TOUCHED` 発生瞬間の直前確定 245 本の M1 バーから `K-124` 14特徴（`vel5, vel13, decel, wick1, wick3, stoch13, stoch34, stoch_v13, do_margin34, do_margin89, bb_width34, bb_exp34, pullback_log_mins, pre_fill_impulse`）を算出可能にする。
* `LinearScoreLoader.mqh` は `Files/MTF_AI_Trade/` から標準化パラメータ (`mu, sd/rms, w, intercept`) を読み込み、任意モデル（`4H FS5`, `1H VolInter+4H`, `1M 19f/20f`）の推論値を計算する。重みファイルが存在しない場合でもエラー停止せず、`NO_WEIGHTS_GEOMETRIC_ONLY` モードでフォールバック継続する設計とする。

---

### 5.2 Phase 2：可視化インジケーター (`Indicators/MTF_AI_Trade/`)

#### ① `MTF_SA_ReversalTrail_Overlay.mq5`（メインチャート・`M1 / H1 / H4` 全対応）
* **バッファ／オブジェクト描画要素**:
  1. `4H N55 L_swing`（実線）および `N55 L_sma`（破線）の現在有効な反転候補ライン（上昇突破監視・下落突破監視）。
  2. `confirm_level = L_rev ± delta_conf * ATR_4H` の薄いガイド線・突破マーク（矢印）。
  3. 動的トレール戻り線 `L_ent`（ステップ状の太線：張り付き中はグレー、**非張り付き離陸 (`L_ent != L_rev`) 中は緑**、タッチ地点マーカー表示）。
  4. 任意の `1H HAR-RV q90` 安全上限・下限バンド（ON/OFF 可能）。
* **HUD（チャート右上コーナー・`BTCUSD / BTCUSDs` 対応）**:
  - 銘柄名（例：`BTCUSDs (Demo) / M1`）、時刻同期状態
  - 4H 親状態（`N55 SMA傾き`, `L_swing` までの距離 ATR, 重み読込時は `4H FS5` スコア）
  - 1H レジーム＆ブレーキ（`h1_vol_z` 数値 + **`OK` (緑) / `BRAKE > +0.5` (赤警告)** バッジ）
  - トレール状態（`IDLE / CONFIRM / TRAILING (非張付 +X.XX ATR) / TOUCHED (改善 +X.XX ATR)`）
  - タッチ発生時のみ直近イベントの `1M` 要約（`pre_fill_impulse`, `pullback_mins`, 19f/20f スコア（利用時））を表示。

#### ② `MTF_SA_RegimeSubwindow.mq5`（サブウィンドウ）
* `Plot 0`: `h1_vol_z` ライン（固定基準線 `0.0` および **`+0.5` ナイフ警戒閾値ライン**）
* `Plot 1/2`: `MtfBbField` 連続体傾き (`continuum slope`) または `N55 L_dropout` 距離（ATR 正規化）
* `Plot 3`: マルチスケール整合ステータスヒストグラム（色分けによるレジーム視認）

---

### 5.3 Phase 3：検証・パリティ確認ツール (`Scripts/` & `Experts/`)

#### ① `Scripts/MTF_AI_Trade/Export_Parity_CSV.mq5`
* 実行チャート（`BTCUSD` または `BTCUSDs` の `M1` / `H1` / `H4`）上の直近 `InpBarsCount` 本（既定 1000 本）の確定バーについて、以下を `Files/MTF_AI_Trade/parity_<SYMBOL>_<TF>.csv` へ出力する：
  `utc_time, open, high, low, close, log_atr20, h1_vol_z, rv_1, rv_5, rv_21, parkinson_5, atr_log_14, n55_l_swing_up, n55_l_swing_dn, n55_l_sma, n21_l_dropout`
* これにより Python 側 (`175-cs05/run.py` 等) と数値完全一致（誤差 `< 1e-8`）を機械検証できる。

#### ② `Experts/MTF_AI_Trade/MTF_SA_VisualValidator_EA.mq5`
* **安全規定**: デフォルトで `input bool InpDryRunVisualOnly = true;` とし、ライブ・テスター問わず **実発注を行わず、確認抜け・トレール追従・タッチ・`h1_vol_z` ブレーキ判定および CS-14 構造エグジットの可視化と `Files/MTF_AI_Trade/events_<SYMBOL>.csv` 記録に特化** する。
* Strategy Tester ビジュアルモード（`M1` モデル全ティックまたは 1分足 OHLC、`BTCUSD` / `BTCUSDs` 両対応）で回し、ライン描画・HUD 更新・イベント CSV 出力が止まらずエラーゼロで完走することを検証する。

---

### 5.4 Phase 4B：CS-14 クリーン MacroBox・Ideal Info 32f・動的 `1D` 親波構造エグジット統合 (`K-140..K-145`)

`CS-12..CS-14` で非普遍パッチ（`SA_1DShield`, `4h_sa_flip`）を完全排除し、因果・対数双対対称なクリーン統合プロファイル（**`CS14_P1_LS10_Curv` (`Calmar 5.09`)** / **`CS14_P2_NoLS_CurvWith` (`B26Cal 3.65, B26 +100.59%, L/S両黒`)**）を MT5 (`v3.00`) へ統合した：

| Phase 4B 追加・拡張モジュール | 知見 | 役割・実装契約 |
|---|---|---|
| `mql5/scripts/export_cs14_weights.py` | `CONC-INF-001, K-136` | `< 2026-04-01` 厳格封印下で 32 特徴量 Ideal Info 重み 4 ファイル (`weights_i3_hold.json`, `weights_i4_rev.json`, `weights_i4_exhaust.json`, `weights_i5_eff.json`) および causal OOS Z-score 統計 (`z_mu, z_sd`) を出力 |
| `Models/LinearScoreLoader.mqh` | `K-136` | JSON 内の `z_mu, z_sd` 読込および `PredictZ(x[], clip_abs=3.0)` をサポート（欠損時は中立 `0.0` フォールバック） |
| `Features/ScaleFreeContext.mqh` | `K-132, K-139, K-141` | `1H/4H` マルチスケール崖密度 (`sf_cliff_density`)・逆傾き壁 (`opp_wall_long/short`)・超長期 1D チョップ `sf_macro_chop_z` (`{34,55,89,144}`)・親波整合 `IsWith1DParentTide` を厳密因果実装 |
| `Models/IdealInfoScorer.mqh` | `K-134..K-137, K-145` | `BuildIdealInfo32fVector`（32 次元均等対称特徴ベクトル完全一致）・`CIdealInfoScorer`・Clean ゲート `EvalCs14EntryVeto` / `CalcCs14R3Weight` / `CalcCs14TrailK` を実装 |
| `Execution/ParentTideExitEngine.mqh` | `K-142..K-145` | `CParentTidePosition` クラスが **`ZERO 4h_sa_flip, ZERO SA_1DShield`** 下で `CS14_P1` (`LSwing ±1.0 ATR + CurvRoll`) および `CS14_P2` (`NoLS + with_tide CurvRoll`) を厳密管理（逆行・反転時は閉じた `4H` 足で `4h_pyr_flip` 発動） |
| `Execution/DailyCoreSignals.mqh` | `K-141, K-145` | `slp_cont_1d, pos_cont_1d, sf_macro_chop_z, cs14_core_exposure` および `CalcCs14TargetExposure`（`I4/I5` × `MacroBox` 乗算統合）を追加 |
| `Indicators/.../MTF_SA_RegimeSubwindow.mq5` (`v3.00`) | `K-141, K-144` | 既存 5 プロットを保持しつつ、サブ窓タイトルへライブ `Cliff=... / MCZ=... / D1Slp=...` を重畳表示 |
| `Scripts/.../Export_Parity_CSV.mq5` (`v2.00`) | `K-141, K-144` | `sf_cliff_density, opp_wall_long, opp_wall_short, sf_macro_chop_z, d1_slp_cont` の 5 列を末尾追加（全 25 列） |
| `Experts/.../MTF_SA_VisualValidator_EA.mq5` (`v3.00`) | `K-144, K-145` | `InpDryRunVisualOnly=true` 安全ロック維持、全 7 重み JSON の `#property tester_file` 宣言、`CS14_STOP / CS14_LSWING` 描画、HUD Row 3、および `CS14_ENTRY / CS14_EXIT` ログ出力に対応 |

---

### 5.5 Phase 4C：Overlay `v3.00`・`EXT_1H_SCALES` (`5..1597`) / `sq_pct` パリティ修正・Pre-Holdout 監査

| Phase 4C 改善項目 | 対象ファイル | 内容 |
|---|---|---|
| `EXT_1H_SCALES` & `sq_pct` パリティ修正 | `SymbolUtils.mqh`, `MtfBbField.mqh`, `IdealInfoScorer.mqh` | `MTF_EXT_1H_SCALES[13] = {5..1597}` + `ComputeCustomScales()` を追加し、9 スケール `CS-06` (`3..144`) と分離した上で `g_d1_pyr / g_h4_pyr / g_h1_pyr_ext` で `compute_sq_pct=true` を有効化（Ideal Info 32f がサイレント無効化されるバグと `out_x32[31]` `EMPTY_VALUE` ガードを修正）。 |
| スタンドアロン Overlay `v3.00` | `Indicators/.../MTF_SA_ReversalTrail_Overlay.mq5` | 全 11 プロット（Plot 10 `CS-14 Active Stop`, Plot 11 `CS-14 L_swing Stop` 追加）、`ParentTideExitEngine` 非リペイント状態スナップショット、1D Clean MacroBox + CS-14 Tide/Cliff/OppWall + Ideal32f HUD、7 重み JSON `#property tester_file` 宣言を統合。 |
| EA `v3.10` & RegimeSubwindow `v3.10` | `MTF_SA_VisualValidator_EA.mq5`, `MTF_SA_RegimeSubwindow.mq5` | EA で `g_h1_pyr_ext` (`MTF_EXT_1H_SCALES`, `sq_pct=true`) とウォームアップ確保 (`1H>=2800h/3000本`, `1D>=550d/650本`) を適用。RegimeSubwindow に `OppWall` (`Wall=L../S..`) 表示を追加。 |
| `Export_Parity_CSV v3.00` & Pre-Holdout 監査 | `Export_Parity_CSV.mq5`, `mql5/scripts/verify_mt5_parity.py` | 既定 `InpRespectHoldoutSeal=true` (`< 2026-04-01 UTC` のみ出力)・全 32 列出力（`h1_ext_pos_cont`, `h1_ext_slp_cont`, `z_i3/i4/i5`, `cs14_core_exp` 追加）および Python 側 `--self-test` / `--csv` 自動監査スクリプトを追加。 |

---

## 6. 拡張性コントラクト（将来の戦略移行に備える設計ルール）

1. **Headless ロジック優先**: 将来の自動売買 EA (`CS-06` 以降) は `Indicators/` に対して `iCustom` 依存せず、`Include/MTF_AI_Trade/` を直接 `#include` して高速・完全に決定的（Deterministic）に実行できるようにすること。
2. **配列・ループ計算の最適化**: `OnCalculate` 内では過去全バー毎ティック再計算を行わず、`prev_calculated` と上位足新規確定時刻キャッシュを用い、通常の `M1` ライブ／テスターで高速動作させる。
3. **チャートオブジェクトの後片付け**: インジケーター／EA 終了時 (`OnDeinit`) に自身が生成した接頭辞（例：`MTFSA_`）付きオブジェクトのみを確実に削除し、ユーザーの既存描画線を消さない。

---

## 7. 受け入れ基準 (Definition of Done / QA Checklist)

実装完了時、担当エージェントは以下 **全項目** の証跡を提示すること：
- [ ] 全ファイルが `d:\work\AI-Trade\MTF_AI_Trade\mql5\MQL5\...\MTF_AI_Trade\` 配下に作成され、`*.ex5` 等のバイナリが Git 管理対象に入っていない。
- [ ] `.\mql5\scripts\link_mt5.ps1 -Action Status` で全 5 フォルダが `Linked` を示している。
- [ ] `metaeditor64.exe /compile:... /log` で全 `.mq5` ファイルが **0 error(s), 0 warning(s)** でコンパイル成功している。
- [ ] **`BTCUSD`** および **`BTCUSDs`** の両銘柄、かつ **`M1 / H1 / H4`** の各チャートに `MTF_SA_ReversalTrail_Overlay` と `MTF_SA_RegimeSubwindow` をアタッチし、エキスパートログにエラーやゼロ除算が出ない。
- [ ] `Export_Parity_CSV.mq5` の出力と Python（`175-cs05/run.py`, `src/mtf_bb_field.py`）の同一足計算値の最大絶対差が許容内（`log_atr20`, `HAR-RV`, `L_dropout`, `L_swing` が `< 1e-8`、ブローカー足境界差がある場合も原因と時刻一致範囲を明記）。
- [ ] `MTF_SA_VisualValidator_EA.mq5` を Strategy Tester（`M1`, `BTCUSD` または `BTCUSDs`）で実行し、確認抜け→動的トレール線追従（非張り付き含む）→戻りタッチ・`h1_vol_z` ブレーキ記録が正常に動作する。

---

## 8. 別エージェントへそのまま渡せる依頼プロンプトテンプレート

```markdown
リポジトリ `d:\work\AI-Trade\MTF_AI_Trade` において、仕様書 `04_IMPLEMENTATION/prompts/mt5-agent-handoff-spec.md` (`PROMPT-MT5-001`) に従い、MT5 (`MQL5`) 用の可視化・検証モジュールを実装してください。

前提と作業条件：
1. 作業開始前に既存ファイル `mql5/README.md`、`src/mtf_bb_field.py`、`03_KNOWLEDGE/experiments/175-cs05-4layer-situational-awareness-program/run.py`、`03_KNOWLEDGE/experiments/177-cs05d-dynamic-trail-retrace-and-compact-4layer/run.py` を確認すること。
2. ソース実体は必ず `d:\work\AI-Trade\MTF_AI_Trade\mql5\MQL5\...\MTF_AI_Trade\` に作成・編集すること（`*.ex5` や `*.csv` はコミットしない）。
3. まずは Phase 1 (`Include/`) -> Phase 2 (`Indicators/`) -> Phase 3 (`Export_Parity_CSV.mq5`, `MTF_SA_VisualValidator_EA.mq5`) の順で、最近の重要機能（`4H N55 L_swing/L_sma`、`1H h1_vol_z` ナイフブレーキ、`1M` 非張り付き動的トレール戻り、`HAR-RV` 安全箱、Fibonacci 9スケール基盤）が `BTCUSD` / `BTCUSDs` および `M1 / H1 / H4` で確実に動作することを優先すること。
4. `metaeditor64.exe` でのコンパイル結果（0 errors / 0 warnings）、パリティ検証、およびテスター／チャート動作確認結果を完了報告に含めること。
```
