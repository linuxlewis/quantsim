# quantsim — Implementation Plan

## Overview

Agent-friendly CLI for quantitative simulation of prediction market contracts. Supports multiple providers (Kalshi, Polymarket). Installable via `uvx quantsim`.

## Architecture

```
src/quantsim/
├── __init__.py
├── cli.py                  # Typer CLI entrypoint
├── providers/              # Market data providers
│   ├── __init__.py
│   ├── base.py             # Abstract provider protocol
│   ├── kalshi.py           # Kalshi REST API client
│   └── polymarket.py       # Polymarket CLOB API client
├── models/                 # Simulation models
│   ├── __init__.py
│   ├── monte_carlo.py      # Basic MC + variance reduction (antithetic, stratified, control variate)
│   ├── importance.py       # Importance sampling for tail/rare events
│   ├── particle_filter.py  # Sequential Monte Carlo for real-time updating
│   └── copula.py           # Gaussian, t-copula, Clayton for correlation modeling
├── scoring/                # Calibration & evaluation
│   ├── __init__.py
│   └── brier.py            # Brier score, calibration curves
├── risk/                   # Risk management
│   ├── __init__.py
│   └── var.py              # VaR, Expected Shortfall, position sizing
└── output.py               # Structured output (JSON, table) for agent consumption
```

## Tech Stack

- **Python 3.12+** with `pyproject.toml` (PEP 621)
- **uv** for project management, `uvx` for tool execution
- **typer** for CLI
- **numpy** for numerics
- **scipy** for distributions, copulas, optimization
- **httpx** for async API clients
- **rich** for human-readable table output
- **pydantic** for data models / settings

## CLI Design (agent-first)

All commands output JSON by default (parseable by agents). Use `--human` for rich table output.

```bash
# List available markets
quantsim markets list --provider kalshi --category fed
quantsim markets list --provider polymarket --query "fed rate"

# Get market details
quantsim markets get --provider kalshi --ticker KXFEDRATE-25MAR

# Simulate a single contract
quantsim sim single --provider kalshi --ticker KXFEDRATE-25MAR \
  --method mc --paths 100000

# Simulate with importance sampling (for rare events)
quantsim sim single --ticker ... --method importance --paths 100000

# Evaluate calibration on resolved contracts
quantsim eval brier --provider kalshi --resolved-after 2025-01-01

# Correlation analysis across contracts
quantsim sim correlated --provider kalshi --tickers TICKER1,TICKER2,TICKER3 \
  --copula t --nu 4

# Real-time particle filter (streams updates)
quantsim track --provider kalshi --ticker KXFEDRATE-25MAR \
  --interval 30 --particles 5000

# Risk metrics for a portfolio of positions
quantsim risk var --provider kalshi --portfolio portfolio.json \
  --confidence 0.95
```

## Provider Interface

```python
class MarketProvider(Protocol):
    async def list_markets(self, category: str | None, query: str | None) -> list[Market]
    async def get_market(self, ticker: str) -> Market
    async def get_orderbook(self, ticker: str) -> OrderBook
    async def get_history(self, ticker: str, since: datetime | None) -> list[Trade]
    async def get_resolved(self, since: datetime | None) -> list[ResolvedMarket]
```

## Data Models

```python
class Market(BaseModel):
    ticker: str
    title: str
    provider: str
    current_price: float  # 0-1, implied probability
    volume: float
    expiry: datetime | None
    status: Literal["open", "closed", "resolved"]
    resolution: bool | None  # None if unresolved

class SimResult(BaseModel):
    ticker: str
    method: str
    probability: float
    std_error: float
    ci_95: tuple[float, float]
    n_paths: int
    edge: float | None  # prob - market_price
    variance_reduction: float | None  # vs crude MC

class BrierResult(BaseModel):
    score: float
    n_contracts: int
    calibration: list[CalibrationBucket]
```

## Implementation Phases

### Phase 1: Scaffold + Basic MC
- [x] Project structure, pyproject.toml, CLI skeleton
- [ ] Kalshi provider (list markets, get market, get resolved)
- [ ] Polymarket provider (same interface)
- [ ] Basic Monte Carlo simulator (GBM binary contracts)
- [ ] Variance reduction: antithetic, stratified, control variate
- [ ] Brier score evaluation
- [ ] JSON + table output

### Phase 2: Importance Sampling + Tail Risk
- [ ] Importance sampling with exponential tilting
- [ ] Automatic tilt parameter selection
- [ ] Tail-risk contract detection (low-price contracts)

### Phase 3: Particle Filter
- [ ] Bootstrap particle filter
- [ ] Real-time tracking mode with streaming output
- [ ] Process volatility auto-tuning

### Phase 4: Correlation Modeling
- [ ] Gaussian copula
- [ ] Student-t copula with tail dependence
- [ ] Clayton copula (lower tail)
- [ ] Joint outcome probability for contract portfolios

### Phase 5: Risk Management
- [ ] EVT-based VaR
- [ ] Expected Shortfall
- [ ] Position sizing recommendations
- [ ] Portfolio correlation stress testing
