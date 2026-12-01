# 新增一个策略

以自带的 `example_momentum` 为例。新增一个策略不需要改任何框架文件，只加三样东西：一个策略包、一份 YAML、一个测试文件。

## 1. 策略包

```
strategies/example_momentum/
├── __init__.py     # 登记
├── options.py      # 策略自带的参数（可选）
└── strategy.py     # select()
```

`__init__.py` 只做登记，包目录名必须等于登记名：

```python
from strategies import register
from strategies.example_momentum.options import MomentumOptions
from strategies.example_momentum.strategy import MomentumStrategy

register("example_momentum", MomentumStrategy, options_type=MomentumOptions)
```

- 配置里写 `strategy.name: example_momentum` 时才导入这一个包。`strategies.available()` 只列子包目录名，不导入。
- 不带 `options_type` 时工厂按 `factory(params)` 调用；带了就按 `factory(params, options)` 调用。

## 2. 参数放哪里

**共用参数 `StrategyParams`**（`contracts/models.py`，YAML 的 `params:` 段）是账户、成交、定仓、风控的设置，所有策略共用：

| 字段 | 含义 |
|---|---|
| `target_count`、`minimum_valid_targets` | 目标只数；合格候选少于下限时保持原持仓 |
| `min_listing_days`、`min_liquid_days`、`min_avg_money_20d` | 通用的可交易口径，策略自己决定用不用 |
| `cash_buffer_ratio`、`max_single_weight` | 现金缓冲、单票上限 |
| `rebalance_frequency`、`rebalance_time`、`execution_window_days` | 调仓频率、成交时点、执行窗口 |
| `commission_rate`、`min_commission`、`slippage_rate`、`transfer_fee_rate` | 费用 |
| `partial_fill`、`max_bar_participation`、`max_daily_adv_participation` | 容量约束与部分成交 |
| `risk_mode` 及各组阈值、`daily_risk_control` | 仓位叠加与每日风控 |
| `defensive_etf`、`defensive_cash_reserve` | 防守仓 |
| `account_tax_model`、`dividend_withholding_rate` | 红利税口径 |

**策略自带的参数**写在 YAML 的 `strategy.options`，由策略登记的数据类校验：

```python
@dataclass(frozen=True)
class MomentumOptions:
    lookback_sessions: int = 120
    skip_sessions: int = 20

    def __post_init__(self) -> None:
        if self.lookback_sessions <= self.skip_sessions:
            raise ValueError("lookback_sessions must be greater than skip_sessions")
```

- 未知的键由数据类报错。没有登记参数类型的策略写了非空 `strategy.options` 也会报错。
- 解析后的完整值（含默认值）进入 `config_id`，所以“省略”和“显式写默认值”得到同一个 `config_id`。
- 参数名不要与 `StrategyParams` 的字段重名。重名不报错，但两个值各管各的，容易看错。

## 3. select()

```python
def select(self, ctx: StrategyContext) -> Selection:
    ...
```

`ctx` 里有：

| 字段 | 含义 |
|---|---|
| `asof_date` | 信号用数的截止日（执行日的前一个交易日） |
| `execution_day` | 调仓执行日 |
| `held_codes` | 当前持仓的代码 |
| `features` | 取数入口，带截止日检查 |
| `portfolio` | 执行日 9:30 的账户快照（现金加上一交易日收盘估值），需要按账户规模定权重时用 |

所有数据都通过 `ctx.features.get(名字, ...)` 取：

| 特征名 | 返回 | 选项 |
|---|---|---|
| `factor_snapshot` | 截止日的横截面，每只证券一行 `FactorSnapshot`（可交易标记、因子值） | — |
| `daily_close` | 复权收盘价，`{代码: {日期: 价格}}` | `sessions`：取多少个交易日 |
| `momentum` | 区间收益，`{代码: 收益}` | `lookback_days` |
| `industry` | 行业归属，`{代码: 行业}` | — |
| `market_vol` | 市场波动率 | `lookback_days` |
| `market_trend` | 市场趋势用的价格序列 | `lookback_days` |

`asof` 参数默认是 `ctx.asof_date`。传更晚的日期会抛 `FutureDataError`；就算策略把异常吞掉，运行器也会在这次运行结束前报错。

某个特征允许降级时，在请求里声明：

```python
industry = ctx.features.get(
    "industry",
    fallback=FeatureFallback("industry_provider_failed", "industry provider failed", {}, cache=True),
)
```

非严格模式下取数失败会记一条诊断并返回降级值；严格模式下直接报错。

## 4. 返回 Selection

```python
return Selection(
    selected=tuple(SelectedSecurity(security, score=value) for value, security in ranked),
    valid_candidate_count=len(scored),
    exclusions=exclusions,          # 可选：{证券: (原因, ...)}
    diagnostics={"tradable": 812},  # 可选：会写进计划的诊断信息
)
```

- 没有合适的持仓时，返回空的 `selected` 并设 `keep_existing=True`，框架保持原持仓。
- `SelectedSecurity` 的三种形态可以混用：什么都不填是等权；`weight` 是占账户总资产的目标权重；`shares` 是冻结股数（保持这么多股，不下单）。
- 等权部分默认按整个账户定仓。只想让等权部分占一部分资产时，设 `Selection.equal_weight_fraction`。

## 5. YAML

```yaml
name: example_momentum
start: 2020-01-02
end: 2024-12-31
initial_cash: 1000000

strategy:
  name: example_momentum
  options:
    lookback_sessions: 120
    skip_sessions: 20

params:
  target_count: 20
  minimum_valid_targets: 10

runtime:
  broker: reference
  data_root: data
  factor_run: data/factor_runs/latest
```

完整模板见 [`configs/example-momentum.yaml`](../configs/example-momentum.yaml)。`params` 也可以拆成 `engine`、`portfolio`、`strategy.params` 三组来写，效果相同。

## 6. 测试

[`tests/test_example_momentum.py`](../tests/test_example_momentum.py) 是模板，建议至少覆盖：

1. **排序与选择**：给定一个小横截面，选出的证券和顺序符合预期。
2. **截止日**：用一个记录请求的假特征端口，断言所有请求的日期都等于 `asof_date`；再断言请求更晚的日期会抛 `FutureDataError`。
3. **剔除原因**：ST、非目标板块、流动性不足、历史不足各有一条。
4. **候选不足**：返回空选择且 `keep_existing=True`。
5. **跑通引擎**：用内存行情接上 `BacktestRunner` 和 `ReferenceBroker` 跑一小段。

## 常见问题

- **默认策略是什么？** `strategies.DEFAULT_STRATEGY`，即 `example_momentum`。配置里不写 `strategy.name` 时用它。
- **能不能持有 ETF？** 可以。在 `Selection` 里直接返回 ETF 的 `SecurityId`，并在 `configs/instruments.yaml` 里登记它的资产类别。持有 ETF 的配置要用 `broker: reference`。
- **想在策略里按账户规模算权重？** 读 `ctx.portfolio`，返回带 `weight` 的 `SelectedSecurity`。
