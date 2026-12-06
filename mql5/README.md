# MT5 (`MQL5`) ワークスペース構成ガイド

本ディレクトリは、**`MTF_AI_Trade` リポジトリを唯一のソース実体（Single Source of Truth）** として保ったまま、ローカルの MetaTrader 5 (`MQL5/`) フォルダから透過的に参照・コンパイル・ビジュアル検証を行うためのブリッジ構造です。

---

## 1. ディレクトリ構成 (`MQL5` 標準階層準拠)

```text
mql5/
├── README.md                          # 本ガイド
├── scripts/
│   └── link_mt5.ps1                   # MT5 Terminal Data\MQL5\ への Junction / SymLink 管理ツール
└── MQL5/
    ├── Include/MTF_AI_Trade/          # 拡張可能コアライブラリ (.mqh) [Phase 1]
    ├── Indicators/MTF_AI_Trade/       # チャート可視化インジケーター (.mq5) [Phase 2]
    ├── Experts/MTF_AI_Trade/          # 検証・戦略 EA (.mq5) [Phase 3 / 次期]
    ├── Scripts/MTF_AI_Trade/          # Python パリティ検証用 CSV 出力スクリプト (.mq5) [Phase 3]
    └── Files/MTF_AI_Trade/            # 学習済み重み・パリティ検証 CSV 入出力領域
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
```

* **対象銘柄**: `BTCUSD`（本番用）および `BTCUSDs`（デモ用）
* **主要時間足**: `M1`（1分）・`H1`（1時間）・`H4`（4時間）
* **Strategy Tester ファイル参照の注意**: テスター内のエージェントはサンドボックス化されるため、`Files/MTF_AI_Trade/` 内の設定・重みファイルを参照する EA / インジケーターには `#property tester_file "MTF_AI_Trade\\..."` を記述してください。

---

## 4. 外部 MT5 エージェント向け実装指示書

MQL5 モジュールの詳細設計・数式仕様・Python 参照先・フェーズ別実装手順・受け入れ基準は以下を参照してください：

* [04_IMPLEMENTATION/prompts/mt5-agent-handoff-spec.md](../04_IMPLEMENTATION/prompts/mt5-agent-handoff-spec.md)
