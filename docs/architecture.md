# 架构

```text
数据源（Parquet / 自己实现的行情对象）
            │
            v
  MarketDataPort ── 行情、横截面、公司行为、基准、特征
            │
YAML ─> BacktestConfig ─> BacktestRunner（每日循环）
            │
   ┌────────┼─────────────────────┐
   v        v                     v
 策略层    组合层                账户
 选哪些    定仓、防守仓、估值、   ReferenceBroker
 给不给权重 每日风控、守恒检查    HikyuuBroker
   │        │                     │
   └─ Selection ─> TargetPlan ─> 订单 ─> 成交、拒单
            │
            v
  reporting：净值、成交、计划、指标、HTML 报告
```

## 目录与分工

| 目录 | 内容 |
|---|---|
| `contracts/` | 各层之间的数据对象和接口。`models.py`：订单、成交、持仓、公司行为、`StrategyParams`；`strategy.py`：`Strategy`、`StrategyContext`、`Selection`、带截止日检查的 `FeatureAccessor`；`features.py`：特征名表；`ports.py`：行情与账户接口；`instruments.py`：标的规则表 |
| `strategies/` | 策略层。每个策略一个子包，按名加载 |
| `strategy_core/` | 与数据来源无关的领域逻辑。`portfolio.py`：把 `Selection` 变成目标股数；`execution.py`：订单状态机；`domain.py`：板块、涨跌停、整手等规则 |
| `portfolio/` | 组合层：仓位叠加、防守仓、收盘估值、每日风控、守恒检查 |
| `adapters/` | 行情适配器 `duckdb/`；两个账户 `reference/` 与 `hikyuu/`；共用的公司行为与红利税逻辑 `ledger_core.py`、`personal_tax.py` |
| `orchestration/` | `config.py`：YAML 解析与 `config_id`；`factory.py`：组装；`runner.py`：每日循环；`schedule.py`：调仓日历与成交时点 |
| `warehouse/` | 把源文件映射成 DuckDB 临时视图；启动缓存 |
| `reporting/` | 产物落盘、指标、HTML 报告、与外部平台导出结果的对账 |
| `cli/` | 命令行入口 `python -m cli.main` |

`strategy_core/` 不导入 DuckDB、Hikyuu，也不读文件系统和系统时钟。

## 策略层

- 一个策略是 `strategies/<名字>/` 子包，`__init__.py` 调用 `register("<名字>", 工厂, options_type=可选)`。包目录名等于登记名。
- `strategies/__init__.py` 不含策略清单。`create(name, params, options)` 只导入被点名的那一个包；`available()` 只列子包目录名，不导入。一个包导入失败不影响其它策略。
- 策略只通过 `ctx.features.get(...)` 取数。请求日期晚于 `ctx.asof_date` 会抛 `FutureDataError`，并记进运行器的违规清单，运行失败。
- 策略返回 `Selection`：等权（不填权重）、显式权重（`weight`，占总资产比例）、冻结股数（`shares`）三种可以混在一次返回里。
- 策略自带参数写在 YAML 的 `strategy.options`，由策略登记的数据类校验，解析后的完整值进 `config_id`。

新增策略的步骤见 [extension-guide.md](extension-guide.md)。

## 组合层

| 模块 | 作用 |
|---|---|
| `strategy_core/portfolio.py` | 定仓：现金缓冲、单票上限、整手取整；按排序依次取有参考价的前 `target_count` 只，缺价的跳过并记诊断；显式权重和冻结股数与等权部分分开计算 |
| `portfolio/overlays.py` | 仓位叠加，由 `params.risk_mode` 选择：`none`、`vol`（市场波动率目标）、`portfolio_vol`（所选组合的波动率目标）、`drawdown`、`trend`、`hybrid` |
| `portfolio/sleeve.py` | 防守仓（`params.defensive_etf`）：调仓后的闲置资金买入一只指定的 ETF，作为计划的最后一个目标，每天按真实现金重算上限，只交易净变化，股票优先 |
| `portfolio/daily_risk.py` | 每日风控（`params.daily_risk_control`）：仓位系数下降时缩减持仓和未成交买单；防守仓不算风险仓位 |
| `portfolio/valuation.py` | 收盘估值；持仓没有收盘价时沿用旧价，超过 `stale_mark_after_days` 后按 `stale_valuation_policy` 处理 |
| `portfolio/conservation.py` | 每天收盘后用成交、公司行为、税款记录独立重算现金和持仓，与账户对不上就停 |

## 多资产账户

- 标的规则表 `configs/instruments.yaml` 登记 ETF 的资产类别（国债、商品、跨境、权益）。未登记的代码按股票规则。规则包括最小变动价位、是否 T+0、印花税、过户费、涨跌停、分红是否计税。这张表不进 `config_id`。
- ETF 没有分钟线。`adapters/duckdb/etf.py` 从日线给出按时点的视图：9:30 之前没有当日 K 线，9:30 到 15:00 之间只能看到当日开盘价，15:00 之后才能看到完整日线。盘中的 ETF 订单按当日开盘价成交。
- 股票和 ETF 在同一个账户里持有、成交、分红、估值，走同一条路径。
- 设了 `defensive_etf` 的配置即使写 `broker: hikyuu`，组装时也会改用 `ReferenceBroker`（Hikyuu 账户只支持股票），并留一条诊断记录。
- 两个账户共用 `adapters/ledger_core.py` 的公司行为和红利税逻辑，各自只实现读写现金与持仓的窄接口 `LedgerPort`。
- 除权日早盘估值：股票和 ETF 的估值价在入账当天都按除权价折算（减每股现金，再除以 1 + 送转比例），所以除权日 9:30 的总资产等于前一日收盘权益。

## 每个交易日的顺序

1. `begin_day`：结算延后到账的送转股和红利。
2. 当日除权的公司行为入账。
3. 新的调仓周期第一天：取 9:30 总资产，调用策略 `select`，由组合层生成计划。
4. 开了每日风控的配置：检查是否需要缩仓。
5. 执行窗口内按计划下单：先卖后买。
6. `close_day`，收盘估值，守恒检查。

成交时点由 `orchestration/schedule.py` 的对象决定：`runtime.execution_price_model: next_close` 时在调仓时点的 K 线上决策、按下一根 K 线的收盘价成交；否则按调仓时点 K 线的开盘价成交。调仓频率由 `params.rebalance_frequency` 决定（`weekly`、`biweekly`、`monthly`、`bimonthly`、`quarterly`、`semiannual`、`annual`），默认每月。

公司行为的入账日写进 `metadata.json` 的 `corporate_action_booking_dates`，与 `corporate_action_applications` 逐行对应（送转股延后上市时，入账日晚于除权日）。

配股默认放弃（`RightsIssuePolicy.DECLINE`）：记录权益与放弃，不扣现金、不增加股份。

## 运行编号与产物

- `config_id`：影响结果的全部配置（参数、策略名、策略参数、区间、本金）的哈希。
- `run_id`：数据快照编号、运行时配置、代码哈希和本次尝试编号的哈希。
- 每次运行写入 `<artifacts>/<run_id>/`：`equity`、`plans`、`orders`、`fills`、`rejections`、`corporate_action_applications`（CSV / JSON / Parquet 各一份），以及 `metrics.json`、`metadata.json`、`config.json`、`snapshot.json`、`environment.json`、`report.html`。

## 缓存

缓存只为提速，不改变结果。

| 缓存 | 位置 | 说明 |
|---|---|---|
| 分钟线 | `adapters/duckdb/minute_cache.py` | 进程内，按（文件, 年份）分块读入后在内存里切片；遇到可能与 SQL 结果不同的情形退回原查询 |
| 日状态 | `adapters/duckdb/runtime.py` | 进程内，按（证券集合, 日期区间）记住停牌、ST、涨跌停、20 日均额。按证券集合缓存是有意的：DuckDB 窗口均值的末位取决于同一查询里有哪些证券 |
| 公司行为证据登记 | `warehouse/evidence_cache.py` | 磁盘，按输入指纹保存已验证的登记结果；读写出错时退回完整验证 |

环境变量 `LOCAL_BACKTEST_NO_CACHE=1` 关掉磁盘缓存，`LOCAL_BACKTEST_CACHE_DIR` 改缓存目录。

## 对照工具

`tools/golden_compare.py` 比较两次运行的产物目录是否逐项相同（退出码 0 相同，1 不同，2 输入有问题）。改引擎时拿它对照改动前后的结果：

```bash
python -m tools.golden_compare artifacts/<改动前的运行> artifacts/<改动后的运行>
```
