# 意思決定ログ (Decision Log / ADR)

**Doc ID:** HIST-ADR-001  
**Version:** 0.3.0  
**Status:** Accepted  
**Owner:** @makagi  
**Last Updated:** 2026-11-29  
**Related Issues:** [#2](https://github.com/makagi/MTF_AI_Trade/issues/2), [#3](https://github.com/makagi/MTF_AI_Trade/issues/3), [#4](https://github.com/makagi/MTF_AI_Trade/issues/4), [#6](https://github.com/makagi/MTF_AI_Trade/issues/6), [#7](https://github.com/makagi/MTF_AI_Trade/issues/7), [#8](https://github.com/makagi/MTF_AI_Trade/issues/8), [#9](https://github.com/makagi/MTF_AI_Trade/issues/9), [#10](https://github.com/makagi/MTF_AI_Trade/issues/10), [#11](https://github.com/makagi/MTF_AI_Trade/issues/11), [#13](https://github.com/makagi/MTF_AI_Trade/issues/13), [#14](https://github.com/makagi/MTF_AI_Trade/issues/14), [#27](https://github.com/makagi/MTF_AI_Trade/issues/27), [#84](https://github.com/makagi/MTF_AI_Trade/issues/84)  
**Related Docs:** [../00_GOVERNANCE/documentation-architecture.md](../00_GOVERNANCE/documentation-architecture.md), [../00_GOVERNANCE/issue-driven-workflow.md](../00_GOVERNANCE/issue-driven-workflow.md)  

---

## 1. Purpose

本ドキュメントは、プロジェクトの設計方針、アーキテクチャ、戦略、および運用の重要決定（Architecture Decision Records: ADR）を記録する。  
過去の意思決定の背景、検討された選択肢、および採択理由を永続化することで、方針のブレや AI エージェントによる無断変更を防止する。

## 決定一覧 (Summary)

※ 本一覧および詳細セクションは「決定ID（Dxxx）順」で採番・配置しています（過去の決定から時系列に付番されたID順であり、初期記録の遡及記録等による日付の前後はIDを正として管理します）。

| 決定ID | 日付 | タイトル | ステータス | 影響範囲 |
|---|---|---|---|---|
| **D001** | 2026-10-02 | 6層＋2層の成熟度別ドキュメント体系の採用 | 採択 (Accepted) | リポジトリ全般 |
| **D002** | 2026-09-20 | 期間分割の再設計（Train 2020-23 / Val 2024 / Holdout 2025+） | 採択 (Accepted) | 評価・データ |
| **D003** | 2026-09-21 | 1時間足単一テクニカル指標の限界確認とSoft Logic/MTFへの移行 | 採択 (Accepted) | 戦略・特徴量 |
| **D004** | 2026-10-09 | Issue駆動による開発・分析・ドキュメント運用の採用 | 採択 (Accepted) | リポジトリ全般 |
| **D005** | 2026-10-09 | 旧資産の `90_LEGACY/` への隔離（参照専用化） | 採択 (Accepted) | リポジトリ全般 |
| **D006** | 2026-10-10 | 文書層の上下関係統一とStrategyの定義・配置 | 採択 (Accepted) | ガバナンス・仕様 |
| **D007** | 2026-10-10 | 文書メタデータヘッダー規約と承認ライフサイクル（PRマージ＝合意）の定義 | 採択 (Accepted) | ドキュメント全般 |
| **D008** | 2026-10-10 | 評価仕様（SPEC-EVAL-001）の策定と摩擦コスト・期間分割のSSOT化 | 採択 (Accepted) | 仕様・評価 |
| **D009** | 2026-10-10 | 知識管理アーキテクチャの一本化とID体系の統一（Issue連動実験とK-xxx） | 採択 (Accepted) | 知識管理 |
| **D010** | 2026-10-10 | 現行開発環境の再構築（uv・pyproject.toml・動的データパス・最小src） | 採択 (Accepted) | 開発環境 |
| **D011** | 2026-10-12 | AIエージェント3層協調体制・権限境界の確立と実装ドキュメントの更新 | 採択 (Accepted) | 開発体制・Agent規約 |
| **D012** | 2026-10-12 | リスク管理原則（Risk First）の導入と8段階証拠連鎖・反復改善フライホイールの確立 | 採択 (Accepted) | ガバナンス・原則 |
| **D013** | 2026-10-12 | 01_CONCEPTS からの仕様記述分離と作業仮説表現の純化 | 採択 (Accepted) | 概念モデル |
| **D014** | 2026-10-12 | プロジェクト用語集（Glossary）の策定と概念定義の標準化 | 採択 (Accepted) | 概念・語彙 |
| **D015** | 2026-10-12 | プロジェクトビジョン（Scope・Non-Goals・Success Criteria）の明文化と進化サイクルの統合 | 採択 (Accepted) | ガバナンス・ビジョン |
| **D016** | 2026-10-13 | 2026年9月データ追加に伴う期間分割の再定義（レジーム両面検証案） | 採択 (Accepted) | 評価・データ |
| **D017** | 2026-10-13 | 科学的証拠表現の是正とエビデンスレベル（K005見直し含む）の確立 | 採択 (Accepted) | 知識管理・ガバナンス |
| **D018** | 2026-10-13 | 90_LEGACY 旧資産の棚卸しと現行体系への取り込み・再検証方針の策定 | 採択 (Accepted) | 過去資産・知識管理 |

---

## 各決定の詳細

### D001: 6層＋2層の成熟度別ドキュメント体系の採用
- **日付**: 2026-10-02
- **ステータス**: 採択 (Accepted)
- **関連Issue / 根拠資料**:
  - 文書体系正本: [`00_GOVERNANCE/documentation-architecture.md`](../00_GOVERNANCE/documentation-architecture.md)
  - 後続改訂: [D006](#d006-文書層の上下関係統一とstrategyの定義配置), [D007](#d007-文書メタデータヘッダー規約と承認ライフサイクルprマージ合意の定義)
- **文脈・課題**:
  - プロジェクトが発展し、相場認識（MTF）、分析ログ（Analysis Record）、AIエージェント開発基盤などが混在。単一仕様書やフラットなファイル配置では変更頻度の異なる情報が混ざり、人間・AIエージェントの参照効率や保守性が著しく低下していた。
- **検討した選択肢**:
  1. 単一の巨大仕様書（README / SPEC.md）に集約する方式: 情報の追従が困難でコンテキスト窓の浪費と競合が頻発するため却下。
  2. 機能別（feature-based）フラットディレクトリ方式: ガバナンス・普遍概念・実装・運用のライフサイクル・変更頻度の違いを分離できないため却下。
  3. 成熟度・関心事分離（Governance / Concepts / Specifications / Knowledge / Implementation / Operations + History / Legacy）による階層構造（採択）。
- **決定内容**:
  - `00_GOVERNANCE`、`01_CONCEPTS`、`02_SPECIFICATIONS`、`03_KNOWLEDGE`、`04_IMPLEMENTATION`、`05_OPERATIONS` の 6層と、過去資産・履歴を格納する `90_LEGACY`、`99_HISTORY` の 2層（計 6層＋2層）構造を採用。
  - 「普遍概念（Concept）」と「個別システム仕様（Specification）」を分離し、再利用性と AI エージェントの権限境界を確立。
- **結果・影響**:
  - ドキュメント配置規約が確定し、各関心事に応じた文書の分割と参照関係が整理された。
  - その後の運用により、各層の上下関係統一（D006）やPRマージ承認ルール（D007）の基盤となった。

---

### D002: 期間分割の再設計（Train 2020-23 / Val 2024 / Holdout 2025+）
- **日付**: 2026-09-20
- **ステータス**: 採択 (Accepted)
- **関連Issue / 根拠資料**:
  - 出典資料: [`90_LEGACY/STATE.md`](../90_LEGACY/STATE.md) (フェーズ3 期間再設計)
  - 後続改訂: [D008](#d008-評価仕様spec-eval-001の策定と摩擦コスト期間分割のssot化), [D016](#d016-2026年9月データ追加に伴う期間分割の再定義レジーム両面検証案)
- **文脈・課題**:
  - 単一足テクニカル検証において、短いサンプル期間では過学習とレジーム偏り（強気相場のみ等）を見抜けず、非定常な市場変化に耐える頑健なエッジを抽出できなかった。十分な探索期間と厳格な検証・封印期間の明確な分離が必要であった。
- **検討した選択肢**:
  1. 直近データも含めた全期間クロスバリデーション（K-Fold）: 未来データのリークや時系列順序の破壊が発生するため不採用。
  2. 直近1年のみを切り出し、残りを一括検証とする方式: 探索期間が短く、年ごとの構造変化（強気・弱気）を捉えきれないため不採用。
  3. Discovery (2020-2023, 4年間) / Validation (2024, 1年間) / Final Holdout (2025以降, 完全封印) の3分割方式（採択）。
- **決定内容**:
  - Discovery/Train 期間: 2020年〜2023年（4年間）
  - Validation 期間: 2024年（1年間）
  - Final Holdout 期間: 2025年以降（完全封印）
- **結果・影響**:
  - 4年分の年別オーバーレイによる頑健性評価（EDA 05）が可能になり、2025年以降へのデータリークを厳密に遮断した。
  - ※ 2026年9月までのデータ追加に伴い、本決定は [D016](#d016-2026年9月データ追加に伴う期間分割の再定義レジーム両面検証案) にて「案B: レジーム両面検証案」へと発展・再定義された。

---

### D003: 1時間足単一テクニカル指標の限界確認とSoft Logic/MTFへの移行
- **日付**: 2026-09-21
- **ステータス**: 採択 (Accepted)
- **関連Issue / 根拠資料**:
  - 出典資料: [`90_LEGACY/STATE.md`](../90_LEGACY/STATE.md) (フェーズ3〜フェーズ4.7 実験総括)
  - 関連知見: [K-003, K-004, K-005](../03_KNOWLEDGE/knowledge-lineage.md)
  - 関連前提: [A003](../00_GOVERNANCE/assumptions.md)
- **文脈・課題**:
  - 1時間足のSMA, BB, Stoch等によるルールベースおよび機械学習（MoE）検証を行ったが、往復0.4%の摩擦コストに勝てず、Total Returnが大幅なマイナスとなった。
  - 単一足・ハード閾値によるインジケータ組み合わせの限界を認識し、次期戦略の基本設計方針を転換する必要があった。
- **検討した選択肢**:
  1. 1時間足テクニカルのパラメータ・ハイパーパラメータのさらなる最適化: 過学習または取引回避に陥るだけであり、Signal-to-Noise Ratio の絶対的不足を解決できないため却下。
  2. 1分足等の単一短期足での高頻度トリガー追求: コスト控除前の期待値が0%近辺に収束し、ノイズ増大とコスト負けを招くため却下 (K-003)。
  3. ハード閾値の廃止と連続値スコア化（Soft Logic）、多時間軸構造（MTF）の波の同調、および市場内部データ（OI, Funding Rate等）の導入（採択）。
- **決定内容**:
  - 単一足の価格指標単体ではノイズ比率（Signal-to-Noise Ratio不足）および摩擦コストの壁により持続的なプラス期待値を維持することが極めて困難であると判断し、ハードな閾値から連続値による「Soft Logic」、多時間軸（MTF）の波の同調、および代替データ（OI, Funding Rate等）の導入へ移行する。
- **結果・影響**:
  - v4.0特徴量（平滑化同調スコア、マクロ重力逆行スコア等）の開発へ進展した（K-005）。
  - 前提条件 A003（単一足価格テクニカルの制約）および MTFフレームワーク（`01_CONCEPTS/mtf-framework.md`）の設計思想が確立された。


---

### D004: Issue駆動による開発・分析・ドキュメント運用の採用
- **日付**: 2026-10-09
- **ステータス**: 採択 (Accepted)
- **文脈・課題**:
  - ドキュメント体系の再構築、分析、開発環境整備を並行して進める必要があり、作業の動機・判断・結果を追跡可能にする単位が必要であった。
  - 人間と AI Agent の間で作業を受け渡す共通単位がなかった。
- **検討した選択肢**:
  1. ローカルのタスクファイル（旧 `task.md` 方式）で管理する
  2. GitHub Issue / PR で管理する
  3. GitHub Issue / PR に加え GitHub Projects（カンバン）も初期から導入する
- **決定内容**:
  - 選択肢 2 を採用。ドキュメント・環境整備も含め全ての作業を Issue 起点とする（[issue-driven-workflow.md](../00_GOVERNANCE/issue-driven-workflow.md)）。
  - Projects は Simplicity 原則に従い、必要性が確認されてから導入する。
  - 初回のブートストラップ（運用ルール・テンプレート・ラベル整備）のみ Issue 運用前に直接実施する。
- **結果・影響**:
  - 以降のドキュメントレビュー指摘は Issue として起票し、PR で解消する。

---

### D005: 旧資産の `90_LEGACY/` への隔離（参照専用化）
- **日付**: 2026-10-09
- **ステータス**: 採択 (Accepted)
- **文脈・課題**:
  - 現行体系導入前の資産（`CONSTITUTION.md`、`STATE.md`、旧 `knowledge/`、ルート直下の約190個のスクリプト・出力、`src/`、`tools/` 等）が現行体系と混在し、どれが正本か判別できなかった。
- **検討した選択肢**:
  1. `99_HISTORY/` に統合する
  2. 現行体系とも履歴とも別の `90_LEGACY/` に隔離する
- **決定内容**:
  - 選択肢 2 を採用。`99_HISTORY` は現行体系における判断履歴、`90_LEGACY` は過去検討のノウハウ・解析例として参照する資料と位置付ける。
  - 新体系（`00`〜`05`, `99`）以外の資産を全て移動。旧 Agent Skill（`trade-knowledge`）も自動読み込みを避けるため退避。
  - 正本リポジトリは `MTF_AI_Trade` とする（`SakanaAISystemTrade` 側の同名文書は正本ではない）。
- **結果・影響**:
  - `04_IMPLEMENTATION/` の文書内にある `src/`、`tools/kb.py`、`knowledge/records/` 等への参照は旧パスとなるため、別 Issue で更新する。

---

### D006: 文書層の上下関係統一とStrategyの定義・配置
- **日付**: 2026-10-10
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#2](https://github.com/makagi/MTF_AI_Trade/issues/2)
- **文脈・課題**:
  - 文書ごとに階層図の順序（例: Knowledge が Specification の下にある等）が食い違い、動的な知識フィードバックと静的な依存関係が混同されていた。
  - 「Strategy」という語が4つの文脈で多義的に使われており、管理すべき成果物としての Strategy の定義・配置場所・ライフサイクルが未定義だった。
- **検討した選択肢**:
  1. Strategy を独立ディレクトリ（`0X_STRATEGIES/`）として新設する
  2. Strategy を `02_SPECIFICATIONS/strategies/` に配置し、Specification（部品）を有機的に組み合わせたルール一式として定義する
  3. 当面 Strategy を文書体系から除外する
- **決定内容**:
  - 選択肢 2 を採用。
  - 文書間の関係を「静的な参照（依存）関係（Vision → Principles → Concepts → Specifications → Strategies → Implementation → Operations）」と「動的な知識獲得と昇格のサイクル（Knowledge & Validation Loop）」の2軸で明確に分離・図解した。
  - Strategy は「特定の市場仮説に基づき、各仕様（Entry/Exit/Risk等: 部品）を有機的に組み合わせた、名前とバージョンを持つ売買ルール一式」と定義し、`02_SPECIFICATIONS/strategies/` 配下に配置する。
  - Strategy にライフサイクル状態（`Candidate` / `Adopted` / `Retired`）を導入し、都度の「売買判断」や「研究方針」とは明確に区別する。
- **結果・影響**:
  - `00_GOVERNANCE/documentation-architecture.md` および `00_GOVERNANCE/principles.md` を改訂。
  - 知識が仕様・戦略へ昇格する経路が明確化された。

---

### D007: 文書メタデータヘッダー規約と承認ライフサイクル（PRマージ＝合意）の定義
- **日付**: 2026-10-10
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#3](https://github.com/makagi/MTF_AI_Trade/issues/3)
- **文脈・課題**:
  - 文書ヘッダーが不統一で、改訂・承認の責任者や追跡情報が欠如していた。
  - Draft から Accepted への遷移ルールが曖昧で、「合意」「承認」の客観的証跡が定義されていなかった。
- **検討した選択肢**:
  1. コミットログのみで管理し、文書ヘッダーは不要とする
  2. 文書ヘッダーにステータス・バージョン・オーナー・関連Issueを記録し、GitHub PR のマージ操作を公式な承認エビデンスとする
- **決定内容**:
  - 選択肢 2 を採用。
  - 共通テンプレート `00_GOVERNANCE/templates/document-template.md` を作成。
  - ライフサイクル（Draft → Review → Accepted → Used → Deprecated）を GitHub Issue / PR フローと連動させ、人間の PR マージを正式な承認記録と規定。
  - AI Agent による PR の自己マージ（自己承認）を禁止。
- **結果・影響**:
  - `00_GOVERNANCE/documentation-architecture.md` §5, §6 を改訂。
  - 全文書の標準フォーマットが確定し、Issue #11（全文書の書式・文体の統一）のブロッカーが解消。

---

### D008: 評価仕様（SPEC-EVAL-001）の策定と摩擦コスト・期間分割のSSOT化
- **日付**: 2026-10-10
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#4](https://github.com/makagi/MTF_AI_Trade/issues/4)
- **文脈・課題**:
  - 摩擦コスト（0.4%）やデータ期間分割が、`assumptions.md`、`expected-value.md`、`agent-rules.md`、`development-*.md` 等の複数箇所に重複して直書きされていた。
  - 0.4% の算出根拠・内訳（手数料、スプレッド、スリッページ）や、必須評価メトリクス、仮説判定基準の体系的な仕様書が存在しなかった。
- **検討した選択肢**:
  1. `00_GOVERNANCE/assumptions.md` を正本とし、数値を管理する
  2. `02_SPECIFICATIONS/evaluation.md`（評価仕様）を新設して正本とし、算出根拠・必須メトリクス・判定基準と合わせて体系化する
- **決定内容**:
  - 選択肢 2 を採用。
  - `02_SPECIFICATIONS/evaluation.md` (SPEC-EVAL-001) を作成し、評価規律の単一情報源（SSOT）とする。
  - 摩擦コストモデル（往復0.40% = 手数料0.10% + スプレッド0.10% + スリッページ0.20%）、データ期間分割（Discovery 2020-23 / Validation 2024 / Holdout 2025+）、必須評価メトリクス、合否基準を一元管理。
  - `assumptions.md` は前提条件（市場コストが0.40%以内に収まる前提）のみに純化し、他文書の数値直書きを評価仕様へのリンク参照に置き換えた。
- **結果・影響**:
  - 02_SPECIFICATIONS 層の最初の仕様書が成立し、リサーチとバックテストの評価規律が確立された。

---

### D009: 知識管理アーキテクチャの一本化とID体系の統一（Issue連動実験とK-xxx）
- **日付**: 2026-10-10
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#6](https://github.com/makagi/MTF_AI_Trade/issues/6)
- **文脈・課題**:
  - 旧ナレッジベース（`ANL-*` / `FIND-*` / `HYP-*`）と `03_KNOWLEDGE`（`H001` / `E001` / `K001`）の ID 体系が衝突・二重管理となっていた。
  - Analysis Issue の起票（仮説事前登録）と、自己完結した実験コード・出力成果物のリポジトリ内保存形式との関係が未定義だった。
- **検討した選択肢**:
  1. 旧 ANL 形式と kb.py をそのまま移植する（Issue との二重管理が発生）
  2. 03_KNOWLEDGE の H/E/K 手書き形式を維持する（複数エージェント並行作業時のID採番衝突リスク）
  3. Analysis Issue 番号（`#N`）を実験ディレクトリ ID に採用し、自己完結レコード形式で実験を蓄積、厳選知見のみ `K-xxx` として採番管理する
- **決定内容**:
  - 選択肢 3 を採用。
  - 3層アーキテクチャ（Layer 1: Analysis Issue `#N` 事前登録 $\rightarrow$ Layer 2: `03_KNOWLEDGE/experiments/<N>-<slug>/` 自己完結実験記録 $\rightarrow$ Layer 3: `knowledge/` & `knowledge-lineage.md` の `K-xxx` 体系化知識）を確立。
  - 旧資産（`90_LEGACY/knowledge/records/`）の過去レコードは再採番せず、そのままの ID で出典として引用する方針を確定。
  - 既存の K001〜K005 を `K-001`〜`K-005` として再整理し、`90_LEGACY/` 配下の元レコードへの出典リンクを紐付けた。
- **結果・影響**:
  - `03_KNOWLEDGE/README.md`、`knowledge-lineage.md`、`04_IMPLEMENTATION/development-workflow.md` を改訂。
  - 仮説検証のワークフローと成果物配置が完全に統一された。

---

### D010: 現行開発環境の再構築（uv・pyproject.toml・動的データパス・最小src）
- **日付**: 2026-10-10
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#14](https://github.com/makagi/MTF_AI_Trade/issues/14)
- **文脈・課題**:
  - D005 で旧コードを `90_LEGACY/` へ退避したため、現行の `src/` および `tools/` が空となり、Analysis Issue を即時実行するための環境が存在しなかった。
  - データ保存パス（`D:\work\AI-Trade\Data`）が旧コード内でハードコードされていた。
- **検討した選択肢**:
  1. 旧 `requirements.txt` とハードコードパスを維持する
  2. `pyproject.toml` + `uv` で一元管理し、環境変数による動的データパス解決と Holdout 遮断ガード付きデータローダーを新設する
- **決定内容**:
  - 選択肢 2 を採用。
  - `pyproject.toml` を作成し、`uv` による仮想環境同期・パッケージ管理を標準化。
  - `src/config.py`: 環境変数 `MTF_DATA_DIR` 優先の自動探索と `SPEC-EVAL-001` 準拠定数を定義。
  - `src/data_loader.py`: Holdout 期間アクセス遮断ガードと Discovery/Validation 分割ローダーを実装。
  - `src/evaluation.py`: `SPEC-EVAL-001` 準拠の必須メトリクス・年別分解計算モジュールを新設。
  - `tools/kb.py`: 新アーキテクチャ（`03_KNOWLEDGE/experiments/<N>-<slug>/`）対応の実験作成 CLI を新設。
- **結果・影響**:
  - `04_IMPLEMENTATION/development-environment.md` を改訂。
  - 新規 Analysis Issue の即時実行およびバックテストが可能な環境が整備された。

---

### D011: AIエージェント3層協調体制・権限境界の確立と実装ドキュメントの更新
- **日付**: 2026-10-12
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#13](https://github.com/makagi/MTF_AI_Trade/issues/13)
- **文脈・課題**:
  - D005 および D010 に伴い、`04_IMPLEMENTATION/` 配下の各ドキュメント（`development-workflow.md`, `agent-rules.md`, `development-environment.md`）に残存する旧パス参照（`knowledge/records/`, `reports/`）と新環境（Python 3.11, uv, `src/`, `tools/kb.py`, `03_KNOWLEDGE/experiments/`）との不整合を解消する必要があった。
  - 人間オペレーターが日常的にスマホから開発・分析を進めるにあたり、要件定義・開発管制・コーディングエージェントの分担および権限境界（勝手なPRマージやHoldoutアクセスの防止）を単一情報源（SSOT）として明文化する必要があった。
- **検討した選択肢**:
  1. 単一のAIアシスタントに全権限を委ね、都度チャットで指示する
  2. 3層協調アーキテクチャ（第1層: Requirements Agent = Antigravity、第2層: SSOT = GitHub、第3層: Orchestrator = Orca ＋ マルチエージェント群: Antigravity/Codex/Open Claw/ローカルLLM）と Human Gate（人間のみがPRマージ権限を持つ）を導入し、権限境界を `04_IMPLEMENTATION/agent-rules.md` に集約する
- **決定内容**:
  - 選択肢 2 を採用。
  - **第1層 Requirements Agent (Antigravity)**: 要求理解、コードベース・仕様・知見調査、Issue起票/更新を担当。権限は Read + Create/Update Issue に限定（直接コード変更やPRマージ権限は持たない）。
  - **第2層 SSOT (GitHub)**: GitHub Issues をバックログ・作業指示書、PR / Actions を変更差分・CIテスト・定量評価の記録基盤とする。
  - **第3層 Orchestrator (Orca) ＆ マルチエージェント群**: Orca が Issue を起点として開発ブランチ作成・タスク分解を行い、Antigravity, Codex, Open Claw, ローカルLLM (LM Studio / Lemonade) 等のマルチエージェント群をプラグイン可能として実装・実験（`tools/kb.py`）・検証（`SPEC-EVAL-001`）を実行、PRを作成する。
  - **Human Gate 原則**: AIによる PR の自己承認・自己マージは厳禁とし、合意および main 反映の権限は人間オペレーターのみが保持する。
  - `04_IMPLEMENTATION/` 配下の全ドキュメントおよび `03_KNOWLEDGE/README.md` を新開発環境と新アーキテクチャに完全同期。
- **結果・影響**:
  - `04_IMPLEMENTATION/agent-rules.md` がエージェント行動規範・権限境界の SSOT として確定。
  - `04_IMPLEMENTATION/` 内のリンク切れ・旧パス参照が完全に解消された。

---

### D012: リスク管理原則（Risk First）の導入と8段階証拠連鎖・反復改善フライホイールの確立
- **日付**: 2026-10-12
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#7](https://github.com/makagi/MTF_AI_Trade/issues/7)
- **文脈・課題**:
  - トレードシステムとして最重要である「リスク管理・資金保全（存続性優先、破産確率排除、ドローダウン制約）」が `principles.md` に明文化されていなかった。
  - `principles.md` §1.1 の認識連鎖が `Observation` から始まっており、`mtf-framework.md` §5 の `Fact → Observation → Interpretation` と不整合だった。
  - AIエージェントの役割記述が `principles.md` と `04_IMPLEMENTATION/agent-rules.md` で重複していた（SSOT原則違反）。
  - M1（ガバナンス/環境） $\rightarrow$ M2（Agent QA・管制） $\rightarrow$ M3（特徴量・仮説検証） $\rightarrow$ M4（戦略・実運用）の反復改善ループおよび「特徴量理解の深化による戦略昇格」が原則として明文化されていなかった。
- **決定内容**:
  - **Risk First 原則の新設**: 収益性最大化よりも資金存続性・破産確率の排除を最優先とし、下方リスクの厳格な切断とドローダウン制約を最高位原則として明記。
  - **8段階証拠連鎖への統一**: `Fact → Observation → Interpretation → Hypothesis → Experiment → Evidence → Conclusion → Decision` を定義し、未検証仮説の確定事実化を厳禁化。
  - **エージェント規約の SSOT 化**: 具体的な役割・権限境界は `04_IMPLEMENTATION/agent-rules.md` を正本とし、`principles.md` は原則のみを規定。
  - **継続的改善フライホイール（§10）の確立**: 特徴量に対する知識（`K-xxx`）を高めてから戦略（M4）へ昇格させる方針、および M3 の実験ミスを M2（Canary Benchmark）へ還元する自己進化ループを明文化。
- **結果・影響**:
  - `00_GOVERNANCE/principles.md` を v0.2.0 へ全面改訂。
  - `04_IMPLEMENTATION/development-workflow.md` にも反復改善フライホイールを追記。

---

### D013: 01_CONCEPTS からの仕様記述分離と作業仮説表現の純化
- **日付**: 2026-10-12
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#5](https://github.com/makagi/MTF_AI_Trade/issues/5)
- **文脈・課題**:
  - `01_CONCEPTS/` の各文書内に、特定の実装・時間軸・パラメータ（具体値: Weekly/Daily/4H/1H/15m/1m, ATR(14), -2 ATR, Armed状態等）が混入していた。
  - 「圧倒的に強い影響力」「ダマシとなる確率が極めて高い」「最も優位性が高い」「唯一の構造」といった未検証の主張や断定表現が散見され、`principles.md` §2（事実と仮説の分離）に抵触していた。
- **決定内容**:
  - `01_CONCEPTS/` の全5文書（`mtf-framework.md`, `market-structure.md`, `volatility.md`, `expected-value.md`, `market-regime.md`）から具体的パラメータ記述を分離し、「普遍的な相場概念・モデル」に純化。
  - 具体値（足の長さ、ATR期間等）はあくまで「代表例」として注記し、正式な定数・計算式は `02_SPECIFICATIONS/` に委ねる構造を徹底。
  - 断定的な未検証主張を「当システムにおける作業仮説（Working Hypothesis）」として表現を是正。
  - 全5文書に標準メタデータヘッダー（Doc ID, Version, Status, Related Issues/Docs）を配備。
- **結果・影響**:
  - Concept（普遍モデル）と Specification（具体パラメータ）の境界が厳格化され、AIエージェントによる仕様の無断混入が防止された。

---

### D014: プロジェクト用語集（Glossary）の策定と概念定義の標準化
- **日付**: 2026-10-12
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#12](https://github.com/makagi/MTF_AI_Trade/issues/12)
- **文脈・課題**:
  - プロジェクト内で用いられる独自用語（マクロ重力、Soft Logic、平滑化同調スコア、ファンアウト速度、波の伝播、Armed状態等）や一般用語（Fact/Observation/Interpretation、Regime、Squeeze/Expansion、摩擦コスト、Human Gate等）の定義が一元化されておらず、人間とAIエージェント間の認識の齟齬が生じるリスクがあった。
- **決定内容**:
  - `01_CONCEPTS/glossary.md` を新設し、主要用語を以下の4カテゴリに分類して定義を網羅：
    1. 科学的認識・証拠連鎖（Fact, Observation, Interpretation, Hypothesis, Experiment, Evidence, Conclusion, Decision, Knowledge）
    2. 多時間軸相場認識（マクロ重力, Soft Logic, 平滑化同調スコア, ファンアウト速度, 波の伝播, Armed状態, ロールリバーサル, 流動性プール）
    3. ボラティリティ・統計・レジーム（Squeeze/Expansion, スケール不変性, Market Regime, 非定常性, 期待値, 摩擦コスト, MFE/MAE, Downside Truncation / Upside Convexity）
    4. 開発・AI協調・ガバナンス（Requirements Agent, Orchestrator, Human Gate, SSOT, Canary Benchmark, Deterministic Gate, 継続的改善フライホイール）
  - `00_GOVERNANCE/documentation-architecture.md` の Concept 層一覧に Glossary を追加。
- **結果・影響**:
  - プロジェクト全体の語彙定義が標準化され、エージェントへのプロンプト指示およびドキュメント記述のブレが防止された。

---

### D015: プロジェクトビジョン（Scope・Non-Goals・Success Criteria）の明文化と進化サイクルの統合
- **日付**: 2026-10-12
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#8](https://github.com/makagi/MTF_AI_Trade/issues/8)
- **文脈・課題**:
  - `00_GOVERNANCE/vision.md` において、対象市場（暗号資産 vs 為替）の優先順位、非ゴール（やらないこと）、および「成功」の客観的判断基準（基盤面・戦略面）が未定義であった。
  - §2 と §7 に重複・乖離していたサイクル図が存在していた。
- **決定内容**:
  - **対象市場とスコープ**: Core（高流動性主要暗号資産 BTC/USDT 等）と Extended（主要為替ペア）を定義し、スイング〜デイトレードを対象時間軸として規定。
  - **非ゴール (Non-Goals)**: HFT（ミリ秒レイテンシ競争）、裁量向けリアルタイムシグナル配信bot、第三者資金の預託運用、単一足インジケータによる聖杯探しを明確に除外。
  - **成功基準 (Success Criteria)**:
    - 基盤面: 自律的知見蓄積（K-xxx）、完全再現性（uv run）、Human Gate 遵守。
    - 戦略面: SPEC-EVAL-001 準拠（摩擦コスト0.40%控除後プラス期待値）、年別・レジーム別頑健性、Final Holdout（2025年〜）未見データ検証の合格。
  - **進化サイクルの統合**: 重複していたサイクル図を、8段階証拠連鎖および M1〜M4 継続的改善フライホイールへ統合。
- **結果・影響**:
  - `00_GOVERNANCE/vision.md` を v0.2.0 へ全面改訂し、プロジェクトの境界とゴールが確立された。

---

### D016: 2026年9月データ追加に伴う期間分割の再定義（レジーム両面検証案）
- **日付**: 2026-10-13
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#27](https://github.com/makagi/MTF_AI_Trade/issues/27)
- **文脈・課題**:
  - 市場データが 2026年9月まで追加された（2020年1月〜2026年9月の計81ヶ月 / 約6年9ヶ月）。
  - 従来の期間分割（Train: 2020-2023, Val: 2024, Holdout: 2025+）では、直近約2年分の最新データを探索・検証に活かせず機会損失が大きかった。
  - カレンダー年の形式的な区切りではなく、相場レジームの転換点（2025年5月〜の再上昇、10月〜の再下落）を意識した客観的評価が必要であった。
- **検討した選択肢**:
  1. ユーザー当初案: Train（〜2025/04）、Val（2025/05〜10）、Holdout（2025/11〜2026/09: 11ヶ月）
  2. レジーム両面検証案（案B・採択）: Train（〜2025/04）、Val（2025/05〜2026/03: 11ヶ月）、Holdout（2026/04〜現在: 6ヶ月）
  3. 直近3ヶ月封印案: Train（〜2025/04）、Val（2025/05〜2026/06: 14ヶ月）、Holdout（2026/07〜09: 3ヶ月）
- **決定内容**:
  - 選択肢 2（案B）を採用。
  - **Discovery / Train (`2020-01-01` 〜 `2025-04-30`)**: 約5年4ヶ月の相場サイクル（強気、暴落、停滞、回復）を包括する頑健な探索・学習基盤。
  - **Validation (`2025-05-01` 〜 `2026-03-31`)**: 局面1（2025年5〜10月の上昇局面）と局面2（10月〜2026年3月の下落局面）の両面を含み、片側の相場のみに偏った戦略を確実に排除する約11ヶ月のOut-of-Sample検証。
  - **Final Holdout (`2026-04-01` 〜 現在)**: 直近約6ヶ月の完全未見データによる実運用移行判定（M4前の一発勝負監査）。過度な長期封印による機会損失を回避。
  - `02_SPECIFICATIONS/evaluation.md` (SPEC-EVAL-001 §2)、`src/config.py`、`04_IMPLEMENTATION/development-environment.md` を新期間へ更新。
- **結果・影響**:
  - `src.data_loader` の自動遮断境界が `2026-04-01` に更新され、直近6ヶ月のリークが物理的に防止される。
  - 上昇・下落の両レジームを通じた客観的エッジの検証体制が確立された。

---

### D017: 科学的証拠表現の是正とエビデンスレベル（K005見直し含む）の確立
- **日付**: 2026-10-13
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#9](https://github.com/makagi/MTF_AI_Trade/issues/9)
- **文脈・課題**:
  - バックテストや統計分析の出力に対して「数学的に証明された」「数学的に不可能」「証明済み」「無価値性」といった科学的に過度・誇張された表現が文書内に残存していた。
  - 過去資産から継承した知見 K-005 が、売買シグナルとしての定量検証（SPEC-EVAL-001）を経ていないにもかかわらず「支持（Supported）」と分類されており、判定基準との不整合があった。
- **決定内容**:
  - **証拠レベル（Evidence Levels）の明文化**: `Supported`（SPEC-EVAL-001基準クリア）、`Refuted`（コスト負け・非定常性により棄却）、`Inconclusive`（保留・定性観測のみ）、`Observed`（特定データでの観測）の4段階を定義。
  - **誇張表現の是正**:
    - `knowledge-lineage.md`: K-003 の「無価値性」を「優位性欠如」に是正。
    - `decision-log.md`: D003 の「限界証明」「数学的に不可能」を「限界確認」「持続的プラス期待値の維持が困難」に是正。
    - `assumptions.md`: A003 にエビデンス出典リンク（K-004、D003）を明記。
  - **K-005 のステータス見直し**:
    - 特徴量としての先行性・ノイズ吸収は定性的に観測されたが、売買シグナルとしての定量バックテスト（摩擦コスト控除後評価）が未完了であるため、ステータスを **`Inconclusive`** へ見直し。
- **結果・影響**:
  - `03_KNOWLEDGE/knowledge-lineage.md`、`00_GOVERNANCE/assumptions.md`、`99_HISTORY/decision-log.md` の表現が科学的・統計的に厳密化された。

---

### D018: 90_LEGACY 旧資産の棚卸しと現行体系への取り込み・再検証方針の策定
- **日付**: 2026-10-13
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#15](https://github.com/makagi/MTF_AI_Trade/issues/15)
- **文脈・課題**:
  - 現行体系への移行に伴い `90_LEGACY/` 配下に旧資産を退避・参照専用化したが、過去に検討された重要な研究規律、相場発見、特徴量数式、プロンプト集、および分析コードのどこまでが現行体系に取り込まれており、何が未対応かが一覧化されていなかった。
- **検討した選択肢**:
  1. 旧ファイルを現行ディレクトリへ丸ごと移動・復活させる: 旧環境パス依存や過去の未検証コードが散乱し、新環境の再現性と規律を損なうため却下。
  2. 現行体系への反映状況を棚卸し（Triage）し、未検証・有用な資産のみを後続の個別 Issue 起点で計画的に移植・再検証する（採択）。
- **決定内容**:
  - `90_LEGACY/README.md` に「棚卸し一覧（Inventory & Triage）」を新設し、全旧資産を「【完了】」「【要再検証 / 移植】」「【アーカイブ / 取り込み不要】」の3区分で分類。
  - **完了資産の確定**: `CONSTITUTION.md`（原則・評価仕様へ昇格済）、`STATE.md` 重要発見 1〜7（K-001〜K-004、D003 へ昇格済）、`tools/kb.py`（新仕様へ再構築済）等の取り込み完了を確認。
  - **後続取り込み Issue の特定**:
    1. 特徴量辞書（`DICTIONARY.md`）の形式化・仕様書化（Feature Specifications）
    2. Soft Logic / v4.0 特徴量（`STATE.md` 4.7〜4.8 / K-005）の新環境下での M3 定量再検証
    3. クオンツ分析プロンプト集（`PROMPTS.md`）の Agent QA / ワーカー指示テンプレート化
    4. 有望な過去分析テーマ（Void Edge, BB Squeeze等）の新実験ディレクトリへの移植・再検証
- **結果・影響**:
  - `90_LEGACY/` 内の全資産の取り扱い方針が明確化され、Milestone 1（ガバナンス・文書基盤）の全タスクが完了。次期マイルストーン（M2/M3）への移行ロードマップが確定した。

---

### D019: 判断に迷いがある場合の条件付き上位階層参照（Hierarchical Escalation on Ambiguity）原則と MOR ブラインド先行試行方式の採択
- **日付**: 2026-10-29
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#84](https://github.com/makagi/MTF_AI_Trade/issues/84)
- **文脈・課題**:
  - MTF・階層的SMA分析において、特定の期間（例: `233` や `377`, `610` 等）を固定的な上限や全トレード一律の必須条件としてハードコードすると、主軸階層で既に明確な局面に対して過剰制約となる一方、主軸階層だけで判断がつかないグレーゾーンでは上位の引力や抵抗を見落とす課題があった。
  - また、Missed Opportunity Review (MOR) において、人間が毎回ゼロから全10ケースの Stage A を回答する負荷を下げつつ、この「迷ったら上位階層を確認する」意思決定プロセス自体の有効性を客観的に検証する仕組みが求められた。
- **検討した選択肢**:
  1. 特定の長期パラメータ（`377`, `610` 等）を常時すべてのシグナル・チャートに固定条件として追加する
  2. 特定の数値に依存せず、「主軸階層（スケール $k$）で判断が明確な場合はそこで完結させ、判断に迷い・矛盾がある場合（`unsure`）にのみ、1〜2段階上の階層（$k+1, k+2$）を参照して決着をつける」というスケール不変（Scale-Invariant）の条件付きエスカレーション原則を採択し、MOR のブラインド・サブエージェント先行試行にも同2段階方式を組み込む
- **決定内容**:
  - 選択肢 2 を採用。
  - `00_GOVERNANCE/principles.md`（§3.4）および `01_CONCEPTS/mtf-framework.md`（§4.3）に条件付き上位階層参照（Hierarchical Escalation on Ambiguity）を明文化。
  - `.agent/skills/missed-opportunity-review/SKILL.md` に Stage A1（主軸階層判定）$\rightarrow$ Stage A2（迷いケースの上位階層参照）の2段階ブラインド判定プロセスと、独立コンテキストのサブエージェントによる先行試行テンプレートを策定。
- **結果・影響**:
  - 特定パラメータへの過剰適合を防ぎつつ、迷いが生じる境界局面でのみ解像度を引き上げる汎用的な MTF 意思決定構造が確立された。
  - MOR においてサブエージェントが先行してブラインド判定・エスカレーションを実行し、人間は難問ケースや差分レビューに集中できる高効率なワークフローが可能となった。

---

### D020: スケール相対性の徹底（特定パラメータ固定観念の排除）と上位並行振動・ボトムアップ仮説伝播モデルの概念確立
- **日付**: 2026-10-31
- **ステータス**: 採択 (Accepted)
- **関連Issue**: [#89](https://github.com/makagi/MTF_AI_Trade/issues/89)
- **文脈・課題**:
  - MTF・階層構造の議論において、「長期とは特定の期間数値（例: `233 / 377 / 610 / 987` 等）である」という固定観念に陥りがちであったが、本来「短期・中期・長期」とはどのスケールを切り取っても成立する相対的な階層関係（$\text{Scale}_{k-1} < \text{Scale}_{k} < \text{Scale}_{k+1}$）である。
  - また、MOR-86-01 の負けトレードや取り逃しの分析において、表層的な機械的トレーリングストップや単純な `afs_order_score == 2` の許容といった対症療法ではなく、「なぜ短期で振動が起きるのか（上位階層の転換近傍・並行による往復運動と、上位方向確定後の本格急伸/急落）」および「AFS等の特徴量構造の深掘りと、短期の下値限界から短期上昇を仮説し中期・長期の特徴量応答を前方計算して動きを見極めるボトムアップ仮説伝播」を概念モデルとして確立する必要があった。
- **決定内容**:
  - `00_GOVERNANCE/principles.md`（§3.5）に「階層の相対性と特定パラメータ固定観念の禁止（Scale Relativity & Anti-Dogma Principle）」を明文化。
  - `01_CONCEPTS/mtf-framework.md`（§4.2, §4.5, §4.6）を v0.5.0 へ改訂し、以下を普遍概念として規定：
    1. **スケール相対性の徹底**: 「短期・中期・長期」を特定の期間数値と同一視することを禁止し、任意の相対階層（$k-1, k, k+1$）間のフラクタル関係として定義。
    2. **上位並行時の下位往復振動と方向確定後の本格急伸/急落（§4.5）**: 相対的な上位階層が転換点に近づくか並行しているときは下位でその上下を往復する振動が発生し、上位の方向性が固まると本格的な急上昇・急降下になる構造を明文化。
    3. **複数特徴量統合とボトムアップ仮説伝播モデル（§4.6）**: AFSの重み付け・多数決スコアリングおよびSMA・BB等の統合評価に加え、「短期として下がりようがない場面で短期上昇を仮説 $\rightarrow$ 中期特徴量を前方計算して中期を判断 $\rightarrow$ 中期を仮説して長期特徴量・動態を見極める」仮説伝播モデルを確立。
- **結果・影響**:
  - 特定の移動平均期間への固執（固定観念）がガバナンス・コンセプト両面で排除された。
  - 次期以降の分析・検証（EXP-91〜）において、スケール相対的な上位並行振動の識別と、特徴量間のボトムアップ仮説伝播計算を軸とした本質的な検証へと直結された。

---

### D021: ZLEMA-Native 第一原理再構築パラダイム・純化 `Track Z-B1` (`0.50x` 独立スリーブ) の位置付け・下落相場改善分析への優先着手
- **日付**: 2026-11-28
- **ステータス**: 採択 (Accepted)
- **関連Issues**: [#149](https://github.com/makagi/MTF_AI_Trade/issues/149), [#150](https://github.com/makagi/MTF_AI_Trade/issues/150), [#151](https://github.com/makagi/MTF_AI_Trade/issues/151), [#152](https://github.com/makagi/MTF_AI_Trade/issues/152), [#153](https://github.com/makagi/MTF_AI_Trade/issues/153), [#154](https://github.com/makagi/MTF_AI_Trade/issues/154), [#155](https://github.com/makagi/MTF_AI_Trade/issues/155), [#156](https://github.com/makagi/MTF_AI_Trade/issues/156), [#157](https://github.com/makagi/MTF_AI_Trade/issues/157)
- **文脈・課題**:
  - `EXP-147` 以降、`EXP-149..151` で「SMA 体系のルール・ストップ・執行エンジンを借用して ZLEMA シグナルを制御する」試みが連続して `0` 合格に終わり、`ZLEMA` の位相先行による高頻度反転（`1.24x–2.46x`）と自己オーバーシュート特性に適応した固有の枠組みが必要となった。
  - `EXP-152..156` において純粋な MQL5 `BufferEMAZL` 17階層連続体のみから第一原理で再構築した結果、遅入り順張り `Track Z-A` は `0/16` 全敗した一方、位相非同期・早期点火＋構造純化を施した `Track Z-B1 (L5/L7)` が単体 `PF 5.02..5.85`、`0.50x` リスク配分スリーブで `SPEC-EVAL-001` `10/10 PASS`（`EXP-145 Champion` と `93.9%` 時間非重複）を達成した。
  - 他方、Discovery 上でも 2022 年下落相場・2025 年 Q1 など弱気局面における収益・防御改善の余地が残っている。
- **検討した選択肢**:
  1. SMA 執行エンジンの閾値調整で `EXP-149..151` を再試行する（棄却：`K-099` により構造的不整合が確定）。
  2. 直ちに Validation データを開封し `Track Z-B1` を OOS 評価する（留保：ロング側追加の OOS 開門前に、下落相場の課題分析と純 ZLEMA 弱気物理の確立を優先する）。
  3. **`EXP-145 Champion` を無改変本線として防衛維持しつつ、`EXP-149..156` の成果（`K-099..K-103`）を正式知識として統合・マージし、Validation 未開放のまま Discovery 上で下落相場・弱気レジーム成績改善の第一原理解剖（`#157`）を先に進める**（採択）。
- **決定内容**:
  - 選択肢 3 を採択。
  - ZLEMA 利用時は SMA ルールを単純移植せず、自己オーバーシュート極性反転（`K-100`）、17階層再帰ピラミッド・`Z-BB` 逆転（`K-101`）、および `Track Z-B1` 構造純化規律（`K-103`）に従うことを正本化する。
  - 独立スリーブ統合時は `EXP-145 Champion`（`-9.30% MaxDD`, `10/10 MG`）への無改変防衛と同時非干渉配分（`0.50x` 相当の MDD 防衛枠）を原則とする。
- **結果・影響**:
  - Open 状態であった `#149`〜`#156` を公式実験記録 `156-zlema-native-program-and-zb1-purification` および `K-099..K-103` として統合・完結させ、次期 Issue `#157` にて下落相場の第一原理解剖へ着手する。

---

### D022: 下落相場非対称性・`GlobalBD_24h` 新規ショート子帳簿の非採用確定と `Track Z-B1` 弱気防衛版 (`0.75x`) へのアップグレード
- **日付**: 2026-11-28
- **ステータス**: 採択 (Accepted)
- **関連Issues**: [#158](https://github.com/makagi/MTF_AI_Trade/issues/158), [#159](https://github.com/makagi/MTF_AI_Trade/issues/159), [#160](https://github.com/makagi/MTF_AI_Trade/issues/160), [#161](https://github.com/makagi/MTF_AI_Trade/issues/161), [#162](https://github.com/makagi/MTF_AI_Trade/issues/162)
- **文脈・課題**:
  - `D021` に基づき、Discovery 分割上で下落相場・弱気レジームの成績改善 (`#158..#162`) を第一原理から検証した。
  - BTC 超長期上昇バイアスを考慮し、拡張ピラミッド (`Shear_Phi`, `E_dn_14`, `C_Ov_macro`, `Ceil_Z/Floor_Z`)、ゼロラグ BB (`Log-ZL-BB`, `Z-MAD-BB`, `Vol_Ov`)、17階層 `Z-AFS` (`+11h/+24h` 先行) / `Stoch_d` を構築して 2D ポケット (`M1`/`M2`/`S3`/`M4`) を発見したが、`EXP-161` の厳密 1m 非対称ショート執行監査 (`40/60 bps`) で全 50/50 セルが `Era2 PF <= 1.0` となり単独ショート追加は退けられた。
  - 他方、2022 年冬における `Track Z-B1 L5` の最大 DD (`-10.79%`) が `T5 == LEAD_TURN_BEAR & wk_slp_anchor < -1.50%` に局在することを解明し、`Log-ZL-BB` 拡張上限 (`C_zl_exp_38 <= 0.10` / `<= 0.05`) との統合 (`EXP-162`) で `SA MDD` を `-10.79% -> -6.50%`（`Inc>6h` で `-4.88%`, `D5_L7` `-4.34%`）へ半減しつつ `Era2` を `+61.49% -> +66.37%` へ向上させる防衛則を実証した。
- **検討した選択肢**:
  1. `EXP-160` 2D ポケット (`A1..A4`) のショート閾値を後付けチューニングして強引に採用する（棄却：`K-106` により新規ショート子帳簿の追加は `EXP-145` の `PF 6.90 / MDD -9.30%` を希薄化する）。
  2. 無防衛の `Track Z-B1 L5 Base (0.50x)` に留める（留保：安全に運用可能だが `0.75x` では `Std_Iso MDD -9.65% > -9.30%` となり配分余地が制限される）。
  3. **`GlobalBD_24h` 新規ショート子帳簿追加を見送り、`EXP-145 Champion (N=179, Short 36件)` を無改変防衛した上で、独立ロングスリーブ最有力候補を防衛版 `Track Z-B1` (`D3_L5_DualDef @0.75x Inc>6h` / `C_zl_exp_38 <= 0.05` プラトー `@0.75x Full`) へアップグレード登録し、`EXP-158..162` (`K-104..K-107`) を統合・完結する**（採択）。
- **決定内容**:
  - 選択肢 3 を採択。
  - 新規ショートは今後「既存ロングとの非干渉性 (`CF-SA`)・初期動的レジスタンス損切り・`60 bps` 実耐性」の全条件を事前登録で満たさない限り昇格対象としない。
  - 独立ロングスリーブ `Track Z-B1` においては、弱気防衛 (`~(T5 == LEAD_TURN_BEAR & wk_slp_anchor < -1.50%)`) ＋ `Log-ZL-BB` 拡張上限 (`C_zl_exp_38 <= 0.10` or `<= 0.05`) を標準防衛仕様（`K-107`）として採用候補化する。
- **結果・影響**:
  - `#158`〜`#162` を公式実験 `162-bear-asymmetry-extended-pyramids-and-zb1-defense` および知識エントリ `K-104..K-107` として統合・完了。
  - 次期以降、`Validation (2025-05-01..2026-03-31)` 開門判定を実施する際は `EXP-145 Champion` 単体と防衛版 `Track Z-B1` スリーブ統合 (`0.75x Inc>6h`) を主軸に評価できる体制が整った。

---

### D023: ルール無改変・因果ボラターゲティング＋総レバ上限 (`GrossCap`) の標準オーバーレイ候補採用および MTF BB 階層・`MRH-Long` 3チャネル純化スリーブの公式アーカイブ
- **日付**: 2026-11-29
- **ステータス**: 採択 (Accepted)
- **関連Issues**: [#164](https://github.com/makagi/MTF_AI_Trade/issues/164)
- **文脈・課題**:
  - `EXP-145 Champion + Track Z-B1 D3 @0.75x Inc>6h` (`+838.83%, ClosedMDD -9.30%`) は後半 Era2 (`+211.1%`, 25.2%) と `1m MTM` ベースでのピラミッディング過密ドローダウン (`PeakLev 7.00x, 1m MTM MDD -58.63%, Calmar 14.3x`) に構造的改善余地があった。
  - また、フィボナッチ MTF BB 隣接階層からの反発／ウォーク判定による利益拡大仮説、およびレンジ収穫試作 `MRH-Long` (`N=208, +48.4%, MDD -75.42%`) における成否境界の未分離問題の解決が求められた。
- **検討した選択肢**:
  1. エントリー・エグジット規則に多階層飽和天井利確を組み込み、無フィルタ `MRH-Long` をそのまま追加する（棄却：`K-109` により飽和天井も `8/10` ランナーを早期刈り取り悪化し、無フィルタ `MRH` は `-75.4%` DD で非干渉性を破壊する）。
  2. 無上限ボラティリティ・ターゲティング単独を適用する（棄却：`K-108` によりピラミッディング過密で `1m MTM MDD` が `-115.6%` へ倍増）。
  3. **エントリー/エグジット規則は無改変のまま、因果ボラターゲティング＋総レバ上限 `GrossCap` (`16/16` プラトー `K-108`) を最有力ポートフォリオオーバーレイ候補として採用し、12階層 `(Range_k, Heading_k)` 物理と天井反証 (`K-109`) 及び 3チャネル純化 `MRH-Long` (`P3a_ParMid0_Watr10_StSh15`: `N=59, PF 2.49, 16/16` プラトー, `K-110`) を条件付きニッチ・スリーブ候補として登録する**（採択）。
- **決定内容**:
  - 選択肢 3 を採択。
  - **Track 1 (`K-108`)**: Validation 開門評価において `EXP-145 + Track Z-B1 D3 @0.75x` に対する外付け標準リスクオーバーレイ（中心候補 `target_atr 1.20% × GrossCap 2.00x..2.50x`）として並列検証する。
  - **Track 2 (`K-109`)**: 上昇飽和天井による既存ランナー早期利確を禁止し、`EXP-145` 下方カスケード撤退を維持する。
  - **MRH (`K-110`)**: 無フィルタ `MRH` および `Mid BE` 引き上げを禁止し、直交 3 チャネル条件（`parent_mid_slope_atr >= 0.0` & `width_atr_kz <= 10.0` & `stoch_shear <= 0.15`）および 2D 高件数候補 `P2a_Watr10_StSh12` を `ModeB`/`VolCap` 前提の Validation 追試候補として正本登録する。
- **結果・影響**:
  - `03_KNOWLEDGE/experiments/164-volcap-overlay-and-mtf-bb-forensics/` および `K-108..K-110` が正式統合され、次回以降の Validation 開門評価に向けた 3 階層体制（① 無改変ベース本線 ＋ Track Z-B1 ② Track 1 VolCap オーバーレイ ③ 3チャネル純化 MRH スリーブ）が完全因果保証のもと確定した。

---

### D024: Validation Gate 一発 OOS 全 19 構成反証 (`NO-GO` 確定)・旧系統探索の終了と Final Holdout (`>= 2026-04-01`) 完全封印維持
- **日付**: 2026-11-29
- **ステータス**: 採択 (Accepted)
- **関連Issues**: [#166](https://github.com/makagi/MTF_AI_Trade/issues/166), [#145](https://github.com/makagi/MTF_AI_Trade/issues/145), [#156](https://github.com/makagi/MTF_AI_Trade/issues/156), [#162](https://github.com/makagi/MTF_AI_Trade/issues/162), [#164](https://github.com/makagi/MTF_AI_Trade/issues/164)
- **文脈・課題**:
  - `D023` に基づき凍結した全 19 構成（`EXP-145 Champion`、`Track Z-B1 D3`、`Track 1 VolCap`、`MRH P3a / P2a`）に対し、`SPEC-EVAL-001 §2.2` 準拠の Validation 期間（`2025-05-01..2026-03-31`, `BTC B&H -27.84%`）でパラメータ再調整ゼロの一発勝負 OOS 開門検証（`VAL-001`）を実行した。
  - Pre-Gate Discovery 再現性（`6/6` 完全一致）および連続系列因果性（`max_ret_diff=0.00e+00`、境界トレード `0`）・1m データ整合性（`1H/1M` 最大誤差 `0.00`）はいずれも完璧に成立したものの、OOS 本番成績は **全 `19 / 19` 構成がマイナス**（`Tot -3.18%..-53.52%`, `PF 0.01..0.33`, `WR 12.50%..16.67%`）となった。
  - 6 モジュール構成の本質原因解剖により、(a) Raw コア時点の OOS 失速（`L0 PF 0.39`, `M0 PF 0.37`）を覆い隠した多段フィルター過学習反転（`L0->L6`: Disc `PF 1.99->6.62` vs OOS `PF 0.39->0.02`）、(b) 硬直した超長期絶対条件による暴落ショート完全沈黙（`EngA=0`, `EA0` 単体は `2/PF 4.46/+8.66%`）、(c) `1h` 年率ボラの半減（`80.67%->34.24%`）に伴う `Fee/ATR` 倍増（`0.411x->0.865x`）と `1h` ヒゲストップ狩り（`EngB` 5/6 方向的中刈取り）が原因であると実証された。他方、日足トレンド追随の無調整ベンチマーク（`Trend_1d_Donch_55_20 +14.11%, PF 2.21` / `Trend_1d_SMA_20_50 +12.19%, PF 1.72`）は同じ OOS でプラス生存した。
- **検討した選択肢**:
  1. `2025-05..2026-03` の失敗要因を用いて `EXP-145 / Z-B1 / MRH` の閾値を再調整・再応募する（却下：`SPEC-EVAL-001 §2.2` 違反のデータスヌーピング／カーブフィッティングの延命であり科学的再現性がない）。
  2. 直ちに `Final Holdout (>= 2026-04-01)` を開封し直近相場で再評価する（却下：OOS 全敗のまま最後の一度きりの最終関門を浪費する合理的根拠がない）。
  3. **全 19 構成の昇格を公式に `NO-GO` 棄却し、旧系統の探索をここで公式終了する。`2025-05-01..2026-03-31` は既消費・汚染検証区間として正本記録（`K-111..K-113`）し、Final Holdout (`>= 2026-04-01`) は 100% 未開封・封印維持のまま、次期仕様改定を経て白紙（Clean-Slate）から再出発する**（採択）。
- **決定内容**:
  - 選択肢 3 を採択。
  - `EXP-145 Champion`、`Track Z-B1 D3`、`Track 1 VolCap`、`MRH P3a / P2a` 全 19 構成を実運用昇格対象から正式除外（Refuted / `NO-GO`）とする。
  - `2025-05-01..2026-03-31` を単一未見 Validation 区間として再利用することを永久禁止し、全分析対象期間 `2020-01-01..2026-03-31` を次期 ADR でパージ付き Walk-Forward 開発ユニバースへ再編する。
  - `Final Holdout (>= 2026-04-01)` の厳格封印（`src/data_loader.py` 遮断維持）を堅持する。
- **結果・影響**:
  - `03_KNOWLEDGE/experiments/166-validation-gate-oos-refutation-and-postmortem/` および `K-111..K-113` をアーカイブ完了。
  - 後続の仕様改定 ADR（`SPEC-EVAL-001 v1.0.0`）により、過学習を構造的に防ぐ 5 大関門下での白紙研究フェーズへ移行する。

---

### D025: 評価仕様メジャー改定 (`SPEC-EVAL-001 v1.0.0` / `SPEC-EVAL-002` 体系) — パージ付き WF 開発ユニバース再編・5大過学習防止関門の導入と Final Holdout 再開門条件の厳格化
- **日付**: 2026-11-29
- **ステータス**: 採択 (Accepted)
- **関連Issues**: [#168](https://github.com/makagi/MTF_AI_Trade/issues/168), [#166](https://github.com/makagi/MTF_AI_Trade/issues/166)
- **文脈・課題**:
  - `D024`（`VAL-001` / `#166` / `K-111..K-113`）により、旧評価体制（単一 Discovery `2020-01..2025-04` での直列フィルター積み上げ → 単一 OOS `2025-05..2026-03` 一発検定）の下では、`0 / 19` 構成全敗となる構造的過学習・摩擦耐性不足・絶対尺度ショート崩壊が露呈した。
  - 加えて `2025-05-01..2026-03-31` の全事象・全損益・全 34 トレードが事後解剖により既知となったため、同期間を「純未見 OOS Validation」として再利用する前提が失われた一方、`Final Holdout (>= 2026-04-01)` は依然 100% 未開封・封印状態にある。
  - したがって、今後の白紙研究（Clean-Slate）が同じ罠を踏まず、かつ Final Holdout を不必要に浪費しないための強固な評価規格への刷新が不可欠となった。
- **検討した選択肢**:
  1. 従来どおりの `SPEC-EVAL-001 v0.4.0`（単一 Discovery＋単一 Validation 分割）の境界日付だけをずらして運用し続ける（却下：`2025-05..2026-03` は汚染済みであり、Raw コア検証・複雑性予算・無調整ベンチマーク比較がない限り同じ直列過学習が再発する）。
  2. 直ちに `Final Holdout` を部分解放して新探索区間を作る（却下：最後の完全未見データを探索で消費してはならず、`>= 2026-04-01` 封印原則に反する）。
  3. **`02_SPECIFICATIONS/evaluation.md` (`SPEC-EVAL-001`) を `v1.0.0` (`SPEC-EVAL-002` フレームワーク) へメジャー改定し、(a) `2025-05..2026-03` の単一 Validation 資格の永久退職（汚染会計）、(b) `2020-01-01..2026-03-31`（75ヶ月）の 6 ブロック (`B1..B6`) パージ付き WF 開発ユニバース再編、(c) 5 大過学習防止必須関門（Raw-Core 正 EV・複雑性予算 `<=2`・Purged WF OOS・無調整日足ベンチマーク超え・摩擦対値幅＆無次元対称ショート＆試行回数台帳）、(d) `Final Holdout (>= 2026-04-01)` の封印継続と再開門 4 要件、を SSOT として明文化する**（採択）。
- **決定内容**:
  - 選択肢 3 を採択し、`02_SPECIFICATIONS/evaluation.md`（`v1.0.0`）・`src/config.py`（後方互換保持の上 `WF_DEV_*` / `STRESS_FRICTION_COST` 追加）・`tests/unit/test_data_loader.py` を同期改定する。
  - 以後、すべての新規仮説および戦略候補は `§5.7` Gate 1 〜 Gate 5 を順序どおり通過しない限り、`Final Holdout` への開門提案を行えない。
- **結果・影響**:
  - 旧資産の教訓（`K-111..K-113`）が形式知（ガバナンス・評価仕様＋コード定数 SSOT）として固定化され、白紙からの次世代戦略探索（`1d / 4h-1d MTF` 等、摩擦とボラティリティ構造変化に耐えるシンプルで頑健なコア設計）を公正かつ再現可能に実施できる基盤が確立された。

