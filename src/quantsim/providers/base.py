"""Abstract provider protocol and shared data models."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Protocol

from pydantic import BaseModel, Field


class Market(BaseModel):
    """A prediction market contract."""

    ticker: str
    title: str
    provider: str
    current_price: float = Field(ge=0, le=1, description="Implied probability 0-1")
    volume: float = 0
    expiry: datetime | None = None
    status: Literal["open", "closed", "resolved"] = "open"
    resolution: bool | None = None


class OrderBookLevel(BaseModel):
    """Single price level in an order book."""

    price: float = Field(ge=0, le=1)
    quantity: float


class OrderBook(BaseModel):
    """Order book snapshot."""

    ticker: str
    provider: str
    bids: list[OrderBookLevel] = []
    asks: list[OrderBookLevel] = []
    mid_price: float | None = None


class Trade(BaseModel):
    """Historical trade record."""

    ticker: str
    price: float
    quantity: float
    timestamp: datetime
    side: Literal["buy", "sell"] | None = None


class ResolvedMarket(BaseModel):
    """A resolved prediction market contract."""

    ticker: str
    title: str
    provider: str
    final_price: float = Field(ge=0, le=1, description="Last traded price before resolution")
    resolution: bool
    resolved_at: datetime


class MarketProvider(Protocol):
    """Protocol that all market data providers must implement."""

    async def list_markets(
        self,
        category: str | None = None,
        query: str | None = None,
    ) -> list[Market]: ...

    async def get_market(self, ticker: str) -> Market: ...

    async def get_orderbook(self, ticker: str) -> OrderBook: ...

    async def get_history(
        self,
        ticker: str,
        since: datetime | None = None,
    ) -> list[Trade]: ...

    async def get_resolved(
        self,
        since: datetime | None = None,
    ) -> list[ResolvedMarket]: ...
