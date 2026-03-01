"""Typer CLI entrypoint for quantsim."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Annotated

import typer

from quantsim.output import print_json, print_model_table, print_table

app = typer.Typer(
    name="quantsim",
    help="Quantitative simulation engine for prediction markets.",
    no_args_is_help=True,
)
markets_app = typer.Typer(help="Browse and inspect prediction markets.", no_args_is_help=True)
sim_app = typer.Typer(help="Run simulations on market contracts.", no_args_is_help=True)
eval_app = typer.Typer(help="Evaluate calibration and scoring.", no_args_is_help=True)

app.add_typer(markets_app, name="markets")
app.add_typer(sim_app, name="sim")
app.add_typer(eval_app, name="eval")

ProviderOpt = Annotated[
    str,
    typer.Option("--provider", "-p", help="Market provider: kalshi or polymarket"),
]
HumanFlag = Annotated[
    bool,
    typer.Option("--human", help="Output as rich table instead of JSON"),
]


def _get_provider(name: str):
    """Instantiate a provider by name."""
    match name.lower():
        case "kalshi":
            from quantsim.providers.kalshi import KalshiProvider
            return KalshiProvider()
        case "polymarket" | "poly":
            from quantsim.providers.polymarket import PolymarketProvider
            return PolymarketProvider()
        case _:
            raise typer.BadParameter(f"Unknown provider: {name!r}. Use 'kalshi' or 'polymarket'.")


# ── Markets commands ─────────────────────────────────────────────────────────


@markets_app.command("list")
def markets_list(
    provider: ProviderOpt = "kalshi",
    category: Annotated[str | None, typer.Option("--category", "-c", help="Filter by category/series")] = None,
    query: Annotated[str | None, typer.Option("--query", "-q", help="Search query")] = None,
    human: HumanFlag = False,
) -> None:
    """List available markets from a provider."""
    prov = _get_provider(provider)

    async def _run():
        try:
            return await prov.list_markets(category=category, query=query)
        finally:
            await prov.close()

    results = asyncio.run(_run())

    if human:
        print_table(
            results,
            title=f"Markets ({provider})",
            columns=["ticker", "title", "current_price", "volume", "status"],
        )
    else:
        print_json(results)


@markets_app.command("get")
def markets_get(
    provider: ProviderOpt = "kalshi",
    ticker: Annotated[str, typer.Option("--ticker", "-t", help="Market ticker")] = ...,
    human: HumanFlag = False,
) -> None:
    """Get details for a specific market."""
    prov = _get_provider(provider)

    async def _run():
        try:
            return await prov.get_market(ticker)
        finally:
            await prov.close()

    result = asyncio.run(_run())

    if human:
        print_model_table(result, title=f"Market: {ticker}")
    else:
        print_json(result)


# ── Simulation commands ──────────────────────────────────────────────────────


@sim_app.command("single")
def sim_single(
    provider: ProviderOpt = "kalshi",
    ticker: Annotated[str, typer.Option("--ticker", "-t", help="Market ticker")] = ...,
    method: Annotated[str, typer.Option("--method", "-m", help="mc|antithetic|stratified|control|stacked")] = "mc",
    paths: Annotated[int, typer.Option("--paths", "-n", help="Number of simulation paths")] = 100_000,
    sigma: Annotated[float, typer.Option("--sigma", help="Volatility parameter")] = 0.3,
    human: HumanFlag = False,
) -> None:
    """Simulate a single binary contract using Monte Carlo methods."""
    from quantsim.models.monte_carlo import simulate_mc

    prov = _get_provider(provider)

    async def _run():
        try:
            return await prov.get_market(ticker)
        finally:
            await prov.close()

    market = asyncio.run(_run())

    # Estimate time to expiry in years (default 30 days if no expiry)
    if market.expiry:
        delta = market.expiry.replace(tzinfo=None) - datetime.now()
        t = max(delta.total_seconds() / (365.25 * 86400), 1 / 365.25)
    else:
        t = 30 / 365.25

    result = simulate_mc(
        current_price=market.current_price,
        strike=0.5,
        mu=0.0,
        sigma=sigma,
        t=t,
        n_paths=paths,
        method=method,
    )
    result.ticker = ticker

    if human:
        print_model_table(result, title=f"Simulation: {ticker} ({method})")
    else:
        print_json(result)


# ── Eval commands ────────────────────────────────────────────────────────────


@eval_app.command("brier")
def eval_brier(
    provider: ProviderOpt = "kalshi",
    resolved_after: Annotated[str | None, typer.Option("--resolved-after", help="ISO date filter")] = None,
    human: HumanFlag = False,
) -> None:
    """Evaluate Brier score on resolved contracts."""
    from quantsim.scoring.brier import evaluate_brier

    prov = _get_provider(provider)
    since = datetime.fromisoformat(resolved_after) if resolved_after else None

    async def _run():
        try:
            return await prov.get_resolved(since=since)
        finally:
            await prov.close()

    resolved = asyncio.run(_run())

    if not resolved:
        print_json({"error": "No resolved markets found", "n_contracts": 0})
        raise typer.Exit(1)

    result = evaluate_brier(resolved)

    if human:
        from rich.console import Console
        console = Console()
        console.print(f"\n[bold]Brier Score:[/bold] {result.score:.4f}  ({result.n_contracts} contracts)\n")
        print_table(
            result.calibration,
            title="Calibration",
            columns=["bin_start", "bin_end", "mean_predicted", "mean_realized", "count"],
        )
    else:
        print_json(result)


if __name__ == "__main__":
    app()
