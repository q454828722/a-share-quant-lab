<div align="center">

# A-Share Quant Lab

**逐时点（point-in-time）的 A 股回测框架：策略可插拔，账户按真实交易规则成交**

[![tests](https://github.com/q454828722/a-share-quant-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/q454828722/a-share-quant-lab/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-22c55e)
![market](https://img.shields.io/badge/market-A%20股%20%2B%20场内%20ETF-ef4444)

[快速开始](#-快速开始) · [写一个策略](#-写一个策略) · [架构](#-架构) · [防错设计](#-防错设计) · [接入自己的数据](#-接入自己的数据) · [English](#english)

<img src="docs/assets/quickstart-nav.png" alt="快速上手示例的净值曲线" width="820">

<sub>上图由 <code>examples/quickstart.py</code> 生成：合成行情（固定种子的随机游走）+ 自带的示例策略。不是真实数据，不代表任何策略的表现。</sub>

</div>

---

这是一个只含**框架**的仓库：行情与账户的接口、调仓与成交的模拟、组合层的仓位管理、产物与报告。它不带任何行情数据，也不带任何实际使用的策略；自带的 `example_momentum` 只是一个教科书式的动量模板，用来演示怎么写策略包。

## ✨ 特点

| | |
|---|---|
| 🧩 **策略是一个包** | `strategies/<名字>/` 里放一个类和一行 `register(...)`。引擎按名字加载，不改任何框架代码。策略自带的参数写在 YAML 的 `strategy.options`，由策略自己的数据类校验。 |
| ⏱️ **逐时点取数** | 策略只能通过 `ctx.features` 取数。请求的日期晚于信号截止日，立刻抛 `FutureDataError`，这次运行直接失败。吞掉异常也没用，违规会被单独记下。 |
| 🏦 **按交易规则成交** | 整手、T+1、涨跌停、停牌、最低佣金、印花税、过户费、滑点；单根 K 线和日均成交额的参与率上限；可选部分成交；买不进的单子在执行窗口内顺延。 |
| 📦 **股票和 ETF 同一个账户** | 标的规则表区分国债、商品、跨境、权益 ETF：是否 T+0、要不要印花税、分红计不计税。闲置资金可以自动停放到一只防守 ETF 里，只交易净变化。 |
| 🧾 **公司行为入账** | 现金分红、送转股、配股（默认放弃）、延后上市的红股；红利税支持固定预提和按持有期差别征收（先进先出）。除权日早盘估值按除权价折算。 |
| 🛡️ **每日守恒检查** | 每天收盘后，用成交、公司行为、税款记录独立重算一遍现金和持仓，和账户对不上就停，不会带着错账继续跑。 |
| 📊 **完整产物** | 每次运行输出净值、计划、委托、成交、拒单（CSV / JSON / Parquet 各一份）、指标、配置、输入清单和一份独立的 HTML 报告。运行编号由数据快照、配置和代码哈希决定。 |
| 🔁 **两个账户实现互相对照** | 纯 Python 的 `ReferenceBroker`（多资产）和基于 [Hikyuu](https://github.com/fasiondog/hikyuu) 的 `HikyuuBroker`（纯股票）。两者共用同一套公司行为与税务逻辑。 |

## 🚀 快速开始

需要 Python 3.12。

```bash
git clone https://github.com/q454828722/a-share-quant-lab.git
cd a-share-quant-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # 只用纯 Python 账户
pip install -e ".[dev,hikyuu]"     # 可选：再装上 Hikyuu 账户，用来互相对照
```

不用准备任何数据，直接跑一遍完整流程：

```bash
python examples/quickstart.py --chart nav.png
```

```json
{
  "trading_days": 781,
  "rebalances": 36,
  "fills": 419,
  "rejected_orders": 0,
  "total_return": 0.6405,
  "cagr": 0.1801,
  "max_drawdown": 0.1866,
  "sharpe": 1.05,
  "artifacts": "artifacts/quickstart/0520…"
}
```

`artifacts/quickstart/<运行编号>/` 里有 `report.html`、`equity.csv`、`fills.csv`、`plans.csv`、`rejections.csv`、`metrics.json` 等。示例用的是合成行情，数字本身没有意义，重点是看每一步产出了什么。

跑测试：

```bash
python -m pytest -q
```

## 🧠 写一个策略

一个策略要做的事只有一件：在信号日，根据截止到前一交易日的数据，返回要持有的证券。定仓、取整、下单、成交都由框架完成。

```python
# strategies/my_strategy/strategy.py
from contracts.strategy import SelectedSecurity, Selection, StrategyContext


class MyStrategy:
    name = "my_strategy"

    def __init__(self, params, options=None):
        self.params = params

    def select(self, ctx: StrategyContext) -> Selection:
        rows = ctx.features.get("factor_snapshot")           # 截止 ctx.asof_date 的横截面
        ok = [r for r in rows if r.values.get("has_asof_market_row") and not r.values.get("is_st")]
        ranked = sorted(ok, key=lambda r: r.values.get("pe_ttm") or float("inf"))
        picked = ranked[: self.params.target_count]
        return Selection(tuple(SelectedSecurity(r.security) for r in picked), len(ok))
```

```python
# strategies/my_strategy/__init__.py
from strategies import register
from strategies.my_strategy.strategy import MyStrategy

register("my_strategy", MyStrategy)
```

然后在配置里写 `strategy: {name: my_strategy}` 即可。`Selection` 支持三种写法，可以混用：

| 写法 | 含义 |
|---|---|
| 什么都不填 | 等权 |
| `weight=0.15` | 显式目标权重（占账户总资产的比例） |
| `shares=1200` | 冻结股数：保持这么多股，不产生订单 |

完整步骤、可用的特征名、策略参数怎么声明，见 [docs/extension-guide.md](docs/extension-guide.md)。可以直接照着 [`strategies/example_momentum/`](strategies/example_momentum) 改。

## 🏗 架构

```mermaid
flowchart TB
    subgraph data["数据源（自己接入）"]
        P["Parquet / DuckDB<br/>日线 · 15 分钟线 · 因子 · 公司行为"]
        M["任意实现 MarketDataPort 的对象<br/>例如 quickstart 里的内存行情"]
    end
    CFG["YAML 配置"] --> RUN
    P --> MD["行情适配器<br/>adapters/duckdb"]
    MD --> RUN["BacktestRunner<br/>每日循环"]
    M --> RUN
    RUN --> S["策略层 strategies/<br/>选哪些、给不给权重"]
    S -- Selection --> PL["组合层 portfolio/ + strategy_core/<br/>定仓 · 仓位叠加 · 防守仓 · 每日风控"]
    PL -- TargetPlan --> EX["执行状态机<br/>先卖后买 · 执行窗口 · 顺延"]
    EX -- 订单 --> BR["账户 adapters/<br/>ReferenceBroker · HikyuuBroker"]
    BR -- 成交 / 拒单 --> CK["守恒检查 · 收盘估值"]
    CK --> OUT["reporting/<br/>净值 · 成交 · 指标 · HTML 报告"]
```

| 目录 | 内容 |
|---|---|
| `contracts/` | 各层之间的数据对象和接口：订单、成交、持仓、`Strategy`、`StrategyContext`、带截止日检查的 `FeatureAccessor`、行情与账户端口、标的规则 |
| `strategies/` | 策略层。每个策略一个子包，按名加载；自带 `example_momentum` |
| `strategy_core/` | 与数据来源无关的领域逻辑：目标定仓、订单状态机、板块与涨跌停规则 |
| `portfolio/` | 组合层：仓位叠加、防守仓、收盘估值、每日风控、守恒检查 |
| `adapters/` | DuckDB/Parquet 行情适配器、两个账户实现、共用的公司行为与红利税逻辑 |
| `orchestration/` | 配置解析与 `config_id`、组装、每日循环、调仓日历与成交时点 |
| `warehouse/` | 把源文件映射成 DuckDB 临时视图，启动缓存 |
| `reporting/` | 产物落盘、指标、HTML 报告、与外部平台导出结果的对账 |
| `cli/` | 命令行入口 |
| `examples/` | 不依赖数据文件的快速上手示例 |
| `tests/` | 640 多个测试，绝大多数用合成数据 |

更详细的说明在 [docs/architecture.md](docs/architecture.md)。

### 每个交易日的顺序

1. 结算延后到账的红股和红利。
2. 当日除权的公司行为入账。
3. 调仓周期的第一天：取开盘时的总资产，调用策略的 `select`，由组合层生成目标计划。
4. 开了每日风控的配置：检查是否需要缩仓。
5. 执行窗口内按计划下单，先卖后买；没成交的顺延到窗口内的下一天。
6. 收盘估值，守恒检查。

## 🛡 防错设计

回测最常见的错不是算错收益，而是不知不觉用了未来的数据，或者账对不上。下面这些是运行时的硬约束，违反就停：

| 约束 | 怎么保证 |
|---|---|
| 不用未来数据 | 所有特征请求都带截止日；晚于信号截止日的请求抛 `FutureDataError`，并记入运行器的违规清单 |
| 因子本身逐时点 | 因子表要求 `signal_date > asof_date`，任何公告日期列晚于 `asof_date` 都算违规 |
| 现金与持仓守恒 | 每天收盘用独立的影子账重算，容差 0.05 元，不重置 |
| T+1 与涨跌停 | 账户层按标的规则拒单，拒单原因逐条落盘 |
| 成交价可实现 | 只在真实存在的 K 线上成交；可选“决策后下一根 K 线收盘价成交” |
| 运行可复现 | 同一份数据、配置和代码得到同一个运行编号；产物目录不覆盖 |

## 🔌 接入自己的数据

两条路：

1. **实现 `MarketDataPort`**（`contracts/ports.py`）。十来个方法：交易日、截止某日的横截面、K 线、当日涨跌停与停牌状态、公司行为、基准。[`examples/quickstart.py`](examples/quickstart.py) 里的 `SyntheticMarket` 是一个不到一百行的完整实现。
2. **用自带的 DuckDB/Parquet 适配器**。把文件按约定的布局放好，在 YAML 的 `runtime` 里写路径：

```bash
python -m cli.main run --config configs/example-momentum.yaml --artifacts artifacts
python -m cli.main report artifacts/<运行编号>
python -m cli.main strategies
```

文件布局和必需的列见 [docs/data-contract.md](docs/data-contract.md)。配置项的含义见 [`configs/example-momentum.yaml`](configs/example-momentum.yaml) 和 `contracts/models.py` 里的 `StrategyParams`。

## ⚠️ 说明与局限

- 本项目是研究工具，不构成任何投资建议；回测结果不代表未来表现。
- 仓库不含行情数据、因子数据和任何实盘策略。
- ETF 目前只有日线：盘中的 ETF 订单按当日开盘价成交，这是一个偏保守但滞后的假设。
- 成交模拟是“在 K 线上按规则成交”，不是逐笔撮合，无法反映盘口冲击。
- 只在 macOS / Linux、Python 3.12 上验证过。Hikyuu 是可选依赖：只用 `ReferenceBroker` 时不会导入它，没装时相关测试自动跳过。
- 有 9 个冒烟测试需要真实数据，没有数据时自动跳过。

## 📄 许可证

[MIT](LICENSE)

---

## English

**A-Share Quant Lab** is a point-in-time backtesting framework for China A-shares and exchange-traded funds. This repository contains the framework only: no market data and no production strategy.

- **Strategies are packages.** Drop a class and one `register(...)` call into `strategies/<name>/`; the engine loads it by name. Strategy-specific options live in the YAML section `strategy.options` and are validated by the strategy's own dataclass.
- **Point-in-time by construction.** A strategy reads data only through `ctx.features`; asking for anything dated after the signal cut-off raises `FutureDataError` and fails the run.
- **Realistic accounts.** Board lots, T+1, price limits, suspensions, minimum commission, stamp duty, slippage, participation caps, optional partial fills, and a multi-day execution window.
- **Stocks and ETFs in one account**, with per-instrument rules (T+0 bond/commodity/cross-border ETFs, tax treatment) and an optional defensive sleeve for idle cash.
- **Corporate actions and dividend tax**, including delayed share listings and holding-period tax (FIFO).
- **Daily conservation check.** Cash and holdings are recomputed independently every day; a mismatch stops the run.

```bash
pip install -e ".[dev]"
python examples/quickstart.py --chart nav.png   # full run on a synthetic market, no data needed
python -m pytest -q
```

See [docs/architecture.md](docs/architecture.md), [docs/extension-guide.md](docs/extension-guide.md) and [docs/data-contract.md](docs/data-contract.md) (in Chinese). Research tool only; not investment advice.
