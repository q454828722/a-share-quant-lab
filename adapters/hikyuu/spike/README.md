# Hikyuu capability spike

Run the probe from the project root:

```bash
python3 -m adapters.hikyuu.spike.capabilities > adapters/hikyuu/spike/capability_matrix.json
```

The output is a JSON capability matrix with evidence for each checked operation.
The checked-in `capability_matrix.json` is the result in this local environment;
regenerate it in the environment that will execute the backtest.

The required in-memory capabilities are import/version discovery, a 15-minute
DataFrame/temporary CSV driver/`KData` roundtrip preserving timestamp and OHLC values, and
the `TradeManager` buy/sell/account/cost surface.  If any one fails, the fixed
implementation route is `derived_hdf5_sqlite_cache`; otherwise it is
`in_memory_hikyuu`.

T+1, corporate action, and multi-security values are reported separately.  They
are evidence for later adapter work, not a substitute for the application broker
rules defined by the project contracts.
