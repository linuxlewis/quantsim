# quantsim

Quantitative simulation engine for prediction market contracts. Agent-friendly CLI with structured JSON output.

Supports **Kalshi** and **Polymarket** as data providers. Runs Monte Carlo simulations with variance reduction techniques (antithetic variates, stratified sampling, control variates).

## Installation

```bash
# Install with uv
uv pip install quantsim

# Or run directly with uvx
uvx quantsim --help
```

For development:

```bash
git clone https://github.com/yourusername/quantsim.git
cd quantsim
uv sync
```

## Provider Setup

### Kalshi

Set your API key:

```bash
export KALSHI_API_KEY="your-kalshi-api-key"
```

### Polymarket

Set your API key (optional for public endpoints):

```bash
export POLY_API_KEY="your-poly-api-key"
```

## Usage

All commands output JSON by default (designed for agent/pipeline consumption). Add `--human` for rich table output.

### Browse Markets

```bash
# List open markets on Kalshi
quantsim markets list --provider kalshi

# Filter by category
quantsim markets list --provider kalshi --category fed

# Search Polymarket
quantsim markets list --provider polymarket --query "fed rate"

# Human-readable table
quantsim markets list --provider kalshi --human
```

### Inspect a Market

```bash
quantsim markets get --provider kalshi --ticker KXFEDRATE-25MAR
quantsim markets get --provider polymarket --ticker <condition_id>
```

### Run Simulations

```bash
# Basic Monte Carlo (100k paths)
quantsim sim single --provider kalshi --ticker KXFEDRATE-25MAR

# Antithetic variates
quantsim sim single --provider kalshi --ticker KXFEDRATE-25MAR --method antithetic

# Stratified sampling
quantsim sim single --provider kalshi --ticker KXFEDRATE-25MAR --method stratified

# Control variate (Black-Scholes digital)
quantsim sim single --provider kalshi --ticker KXFEDRATE-25MAR --method control

# All techniques stacked
quantsim sim single --provider kalshi --ticker KXFEDRATE-25MAR --method stacked --paths 500000

# Adjust volatility
quantsim sim single --provider kalshi --ticker KXFEDRATE-25MAR --sigma 0.5
```

### Evaluate Calibration

```bash
# Brier score on resolved Kalshi contracts
quantsim eval brier --provider kalshi

# Filter by resolution date
quantsim eval brier --provider kalshi --resolved-after 2025-01-01

# Human-readable output
quantsim eval brier --provider kalshi --human
```

## JSON Output

All commands emit structured JSON by default:

```json
{
  "ticker": "KXFEDRATE-25MAR",
  "method": "stacked",
  "probability": 0.6234,
  "std_error": 0.0015,
  "ci_95": [0.6205, 0.6263],
  "n_paths": 100000,
  "edge": 0.0234,
  "variance_reduction": 0.42
}
```

## Simulation Methods

| Method | Description | Variance Reduction |
|---|---|---|
| `mc` | Crude Monte Carlo | Baseline |
| `antithetic` | Pairs each Z with -Z | Moderate |
| `stratified` | Divides sample space into strata | Good |
| `control` | Uses BS digital as control variate | Moderate |
| `stacked` | All three combined | Best |

## License

MIT
