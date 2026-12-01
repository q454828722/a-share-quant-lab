# 数据约定

框架不带数据。有两种接法。

## 方式一：自己实现行情对象

实现 `contracts/ports.py` 里的 `MarketDataPort`。最少需要这些方法（`examples/quickstart.py` 的 `SyntheticMarket` 是完整示例）：

| 方法 | 作用 |
|---|---|
| `trading_days(start, end)`、`previous_trading_day(day)` | 交易日历 |
| `factor_snapshot(asof)` | 截止 `asof` 的横截面，每只证券一行 `FactorSnapshot` |
| `bars(securities, start, end, frequency)` | K 线（`frequency` 与配置里的一致，默认 `15m`） |
| `daily_market_state(securities, day)` | 当日是否停牌、是否 ST、涨跌停价、20 日均成交额 |
| `corporate_actions(day)` | 当日除权的公司行为 |
| `benchmark_prices(start, end)` | 基准收盘价序列 |
| `snapshot_manifest()` | 数据快照编号（进入运行编号） |

策略用到哪些特征，就再实现对应的方法：`adjusted_closes`（`daily_close`）、`momentums`（`momentum`）、`industry_map`（`industry`）、`market_volatility`（`market_vol`）、`market_trend_prices`（`market_trend`）。

`FactorSnapshot.values` 是一个字典，放什么由你和你的策略约定。自带的示例策略读这些键：`has_asof_market_row`、`is_st`、`suspend_type`、`listed_days`、`liquid_days_20d`、`avg_amount_20d_yuan`。

## 方式二：DuckDB / Parquet 适配器

`adapters/duckdb` 直接读 Parquet 文件，不建持久表。在 YAML 的 `runtime` 里写路径：

```yaml
runtime:
  broker: reference
  data_root: data                       # 数据根目录
  factor_run: data/factor_runs/latest   # 因子目录
  minute_directory: data/股票数据/行情数据/stock_15min   # 可省略，默认就是这个位置
  benchmark_path: data/benchmark.parquet
  etf_daily_path: data/ETF数据/etf_daily.parquet        # 持有 ETF 时需要
```

### 文件布局

```
data/
├── 股票数据/
│   ├── 行情数据/
│   │   ├── stock_basic_data.parquet      # 证券主表
│   │   ├── stock_daily.parquet           # 全市场日线
│   │   └── stock_15min/<代码>.parquet    # 每只股票一个文件的 15 分钟线
│   └── 财务数据/分红数据/
│       └── dividend_events_source.parquet  # 分红送转
├── 指数数据/sw_l1_daily.parquet          # 行业归属（用到 industry 特征时）
├── ETF数据/etf_daily.parquet             # ETF 日线（持有 ETF 时）
└── factor_runs/<批次>/monthly_factors/**/*.parquet   # 逐时点的横截面
```

目录名沿用了常见的 Tushare 风格数据湖的中文路径。

### 必需的列

列名有多个候选时，取第一个存在的。

| 文件 | 列 |
|---|---|
| `stock_basic_data` | 代码（`ts_code` 等）、`name`、`list_date`、`delist_date`、`exchange` |
| `stock_daily` | 代码、`trade_date`、`open`、`high`、`low`、`close`、`pre_close`、`up_limit`、`down_limit`、`vol`（**手**）、`amount`（**千元**）、`adj_factor`；可选 `is_st`、`suspend` |
| `stock_15min/<代码>` | 时间戳（`datetime` / `timestamp` / `trade_time`）、`open`、`high`、`low`、`close`、`volume`（**股**）、`amount`（**元**）；可选 `adj_factor` |
| `dividend_events_source` | 代码、除权除息日（`ex_dividend_date` / `ex_date`），以及每股现金、送转比例、公告日、登记日等 |
| `monthly_factors` | 代码、`signal_date`、`asof_date`，其余列原样进入 `FactorSnapshot.values` |
| 基准 | `trade_date`、`close`；可选代码列 |
| `etf_daily` | 代码、`trade_date`、`open`、`high`、`low`、`close`、`pre_close`、`vol`、`amount`、`adj_factor` |

单位要注意：全市场日线的成交量按**手**、成交额按**千元**读入，适配器内部换算成股和元；每只股票一个文件的分钟线已经是股和元。

### 逐时点约束

适配器在读取时检查，违反就报错：

- 因子表每一行都要满足 `signal_date > asof_date`。
- 因子表里任何公告日期列（列名含 `ann_date`、`announce_date`、`announcement_date`）不得晚于该行的 `asof_date`。
- 证券的上市、退市、ST、停牌状态按当时的日线记录决定，不用当前状态回写历史。
- 公司行为只有在可得日不晚于除权日时才入账。

### 证券代码

`SecurityId` 带交易所后缀（`.SH` / `.SZ`）；`.XSHG` / `.XSHE` 会规整成 `.SH` / `.SZ`。
