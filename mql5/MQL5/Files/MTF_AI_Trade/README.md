# MQL5/Files/MTF_AI_Trade

Runtime data exchange directory for MTF_AI_Trade MT5 components (linked into `<MT5_Terminal_Data>\MQL5\Files\MTF_AI_Trade`).

## Conventions
- `weights_*.csv` / `weights_*.json` — Pre-trained linear/logistic parameter exports from Python (`4H FS5`, `1H VolInter+4H`, `1M 19f/20f`) for versioned scoring slots. Track small vetted model-config JSONs if needed, or load via `#property tester_file` during Strategy Tester runs.
- `parity_<SYMBOL>_<TF>.csv` — Exported by `Scripts/MTF_AI_Trade/Export_Parity_CSV.mq5` (`BTCUSD`, `BTCUSDs`, `M1`/`H1`/`H4`) for Python parity tests (`*.csv` is gitignored).
- `events_<SYMBOL>.csv` — Diagnostic trade/trail events emitted by `Experts/MTF_AI_Trade/MTF_SA_VisualValidator_EA.mq5` (`*.csv` is gitignored).
