# MT5 (`MQL5`) ワークスペース構成ガイド

本ディレクトリは、**`MTF_AI_Trade` リポジトリを唯一のソース実体（Single Source of Truth）** として保ったまま、ローカルの MetaTrader 5 (`MQL5/`) フォルダから透過的に参照・コンパイル・ビジュアル検証を行うためのブリッジ構造です。

---

## 1. ディレクトリ構成 (`MQL5` 標準階層準拠)

```text
mql5/
├── README.md                              # 本ガイド
├── scripts/
│   ├── link_mt5.ps1                       # MT5 Terminal Data\MQL5\ への Junction / SymLink 管理ツール
│   ├── export_cs06_weights.py             # < 2026-04-01 Holdout封印済み 4H/1H/1M 重みJSONエクスポータ (Phase 4)
│   ├── export_cs14_weights.py             # < 2026-04-01 Holdout封印済み CS-14 Ideal Info 32f JSONエクスポータ (Phase 4B)
│   ├── export_cs35_entry_review_csv.py    # < 2026-04-01 Holdout封印済み CS-35 トレード＆逃した理想点 CSVエクスポータ (Phase 5.3)
│   └── verify_mt5_parity.py               # Pre-Holdout (< 2026-04-01) MQL5静的コントラクト/重み/CSV数値パリティ監査 (Phase 4C–5.3)
└── MQL5/
    ├── Include/MTF_AI_Trade/              # 拡張可能コアライブラリ (.mqh) [Phase 1 / Phase 4–5.3]
    │   ├── Features/MtfBbField.mqh        # Fibonacci最大17711 & EXT_1H_SCALES(5..1597) ComputeCustomScales対応
    │   ├── Features/ScaleFreeContext.mqh  # 1H CliffDensity, OppWall, 1D MacroChop sf_macro_chop_z, 親波同期
    │   ├── Features/ZlemaSrField.mqh      # [Phase 5.1–5.10] Pure-ZLEMA 18スケール / (k,k+1,k+2) トリプレット先読み / RW_Price_Filter / Student-t Cone / F6 / V4 / V1 / Skew
    │   ├── Features/MtfCascadeHbbField.mqh # [Phase 5.6–5.9] H4 15階層 ZLEMA 反転伝播フロント / AFS+Stoch_d / 水平BB激突 / 親子制約カスケード(L0..L4)
    │   ├── Features/MtfTradeLevels.mqh    # [Phase 5.2] 1D/4H/1H 多視点売買・撤退・警戒ライン統合 / 8x摩擦ゲート / コンフルエンス
    │   ├── Models/LinearScoreLoader.mqh   # CSV/JSON 推論 + PredictZ (Zスコア正規化)
    │   ├── Models/FourLayerScorer.mqh     # 4H FS5 / 1H Blend / 1M 19f スコア推論ビルダー
    │   ├── Models/IdealInfoScorer.mqh     # 32f Ideal Info (I3/I4/I5) & Clean CS-14 Veto/Sizing/Trail
    │   ├── Execution/DailyCoreSignals.mqh # 1D C1_MC/S1_MC MacroBox コア (ZERO SA_1DShield)
    │   ├── Execution/MtfEntrySignals.mqh  # [Phase 5.3] 方式B ライブ多視点エントリー判定 & V4*F6 倍率
    │   └── Execution/ParentTideExitEngine.mqh # CS-14 動的 1D 親波役割分離エグジット (P1_LS10_Curv / P2_NoLS_CurvWith)
    ├── Indicators/MTF_AI_Trade/           # チャート可視化インジケーター (.mq5) [Overlay v3.00 / RegimeSubwindow v3.10 / ZlemaField v1.30 / CascadeOsc v1.00 / RangeBands v1.10 / Micro1m v1.00 / TradeLines v1.00 / LiveEntries v1.20 / EntryReview v1.30]
    ├── Experts/MTF_AI_Trade/              # 検証・戦略 EA (.mq5) [VisualValidator EA v3.10, DryRunLock=true]
    ├── Scripts/MTF_AI_Trade/              # Python パリティ検証用 CSV 出力スクリプト (.mq5) [v3.00 32列 / Pre-Holdout封印]
    └── Files/MTF_AI_Trade/                # 学習済み重みJSON・パリティ検証 CSV 入出力領域
        ├── weights_4h_fs5.json            # Global_4H_FS5 (5特徴・偶奇対称線形Ridge)
        ├── weights_1h_volinter.json       # 1H VolInter (10特徴・ボラ相互作用線形Ridge)
        ├── weights_1m_19f.json            # 1M 19f保持確率 (19特徴・L2ロジスティック回帰)
        ├── weights_i3_hold.json           # CS-14 Ideal Info I3 境界保持確率 (32特徴 LogReg)
        ├── weights_i4_rev.json            # CS-14 Ideal Info I4 近傍反転ハザード (32特徴 LogReg)
        ├── weights_i4_exhaust.json        # CS-14 Ideal Info I4 枯渇ハザード (32特徴 LogReg)
        └── weights_i5_eff.json            # CS-14 Ideal Info I5 トレンド効率予測 (32特徴 Ridge)
```

* ソースコードの修正・コミット・PR は **常に本リポジトリ側 (`mql5/MQL5/...`)** で行います。
* コンパイル済みバイナリ (`*.ex5`, `*.ex4`) および検証用出力 CSV (`mql5/MQL5/Files/MTF_AI_Trade/*.csv`) は `.gitignore` で除外されています。

---

## 2. MT5 へのシンボリックリンク / Junction 接続手順

Windows 環境では既定の **`Junction` (`mklink /J`)** を使うと管理者権限や開発者モードなしでそのまま接続できます。

```powershell
# 1. 接続先ターミナルの確認と現在のリンク状態表示（変更なし）
.\mql5\scripts\link_mt5.ps1 -Action Status

# 2. MT5 Terminal Data\MQL5\ 配下の 5 サブフォルダへ Junction 接続を作成
.\mql5\scripts\link_mt5.ps1 -Action Link

# （複数 MT5 ターミナルがある場合はデータフォルダを明示）
.\mql5\scripts\link_mt5.ps1 -Action Link -TerminalDataDir "$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>"

# （NTFS SymLink を使いたい場合）
.\mql5\scripts\link_mt5.ps1 -Action Link -LinkType SymLink

# 3. 接続解除（MT5 側のリンクのみ安全に削除し、リポジトリ実体は無傷）
.\mql5\scripts\link_mt5.ps1 -Action Unlink
```

---

## 3. ビルド・検証コマンド例

MT5 MetaEditor CLI から直接構文・コンパイル検証を行えます（リンク接続後に MT5 側のパスを指定すると `#include <MTF_AI_Trade/...>` がそのまま解決されます）。

```powershell
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" `
  /compile:"$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>\MQL5\Indicators\MTF_AI_Trade\MTF_SA_ReversalTrail_Overlay.mq5" `
  /log

# Phase 5.10: Pure-ZLEMA / (k,k+1,k+2) Triad Cascade Lookahead / 3-Rail RW Projection / CS32_F6 / CS35_V4 & V1
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" `
  /compile:"$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>\MQL5\Indicators\MTF_AI_Trade\MTF_SA_ZlemaField_Overlay.mq5" `
  /log

# Phase 5.2: MTF Multi-Perspective Buy/Sell/Stop/Warning Price Ladder
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" `
  /compile:"$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>\MQL5\Indicators\MTF_AI_Trade\MTF_SA_TradeLines_Overlay.mq5" `
  /log

# Phase 5.3: 方式B Live Entries & 方式A Pre-Holdout CS-35 / Missed-Ideal Entry Review
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" `
  /compile:"$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>\MQL5\Indicators\MTF_AI_Trade\MTF_SA_LiveEntries_Overlay.mq5" `
  /log
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" `
  /compile:"$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>\MQL5\Indicators\MTF_AI_Trade\MTF_SA_EntryReview_Overlay.mq5" `
  /log

# Phase 5.6: H4 Cascade Front, MTF AFS/Stoch_d Exhaustion & Horizontal BB Slam Subwindow
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" `
  /compile:"$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>\MQL5\Indicators\MTF_AI_Trade\MTF_SA_CascadeOsc_Subwindow.mq5" `
  /log

# Phase 5.9: Top-Down Parent->Child Constrained Cascade Range Boxes & State Matrix Overlay (v1.10)
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" `
  /compile:"$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>\MQL5\Indicators\MTF_AI_Trade\MTF_SA_RangeBands_Overlay.mq5" `
  /log

# Phase 5.8: 1m Microstructure & Execution Timing Subwindow
& "C:\Program Files\MetaTrader 5\metaeditor64.exe" `
  /compile:"$env:APPDATA\MetaQuotes\Terminal\<TERMINAL_ID>\MQL5\Indicators\MTF_AI_Trade\MTF_SA_Micro1m_Subwindow.mq5" `
  /log

# 方式A 復習CSV出力（< 2026-04-01 厳格封印, .gitignore 対象）
.\.venv\Scripts\python.exe mql5\scripts\export_cs35_entry_review_csv.py --profile CS35_V4
```

* **対象銘柄**: `BTCUSD`（本番用）および `BTCUSDs`（デモ用）
* **主要時間足**: `M1`（1分）・`H1`（1時間）・`H4`（4時間）
* **Strategy Tester ファイル参照の注意**: テスター内のエージェントはサンドボックス化されるため、`Files/MTF_AI_Trade/` 内の設定・重みファイルを参照する EA / インジケーターには `#property tester_file "MTF_AI_Trade\\..."` を記述してください。

---

## 4. 外部 MT5 エージェント向け実装指示書

MQL5 モジュールの詳細設計・数式仕様・Python 参照先・フェーズ別実装手順・受け入れ基準は以下を参照してください：

* [04_IMPLEMENTATION/prompts/mt5-agent-handoff-spec.md](../04_IMPLEMENTATION/prompts/mt5-agent-handoff-spec.md)
