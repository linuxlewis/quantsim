"""Kalshi REST API client (trade-api v2)."""

from __future__ import annotations

import os
from datetime import datetime

import httpx

from quantsim.providers.base import (
    Market,
    OrderBook,
    OrderBookLevel,
    ResolvedMarket,
    Trade,
)

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"


class KalshiProvider:
    """Async client for the Kalshi prediction market API."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("KALSHI_API_KEY", "")
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers: dict[str, str] = {"Accept": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                base_url=BASE_URL,
                headers=headers,
                timeout=30.0,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def list_markets(
        self,
        category: str | None = None,
        query: str | None = None,
    ) -> list[Market]:
        client = await self._get_client()
        params: dict[str, str] = {"limit": "100", "status": "open"}
        if category:
            params["series_ticker"] = category
        if query:
            params["query"] = query

        resp = await client.get("/markets", params=params)
        resp.raise_for_status()
        data = resp.json()

        return [self._parse_market(m) for m in data.get("markets", [])]

    async def get_market(self, ticker: str) -> Market:
        client = await self._get_client()
        resp = await client.get(f"/markets/{ticker}")
        resp.raise_for_status()
        data = resp.json()
        return self._parse_market(data.get("market", data))

    async def get_orderbook(self, ticker: str) -> OrderBook:
        client = await self._get_client()
        resp = await client.get(f"/markets/{ticker}/orderbook")
        resp.raise_for_status()
        data = resp.json().get("orderbook", resp.json())

        bids = [
            OrderBookLevel(price=lvl[0] / 100, quantity=lvl[1])
            for lvl in data.get("yes", [])
        ]
        asks = [
            OrderBookLevel(price=lvl[0] / 100, quantity=lvl[1])
            for lvl in data.get("no", [])
        ]
        mid = (bids[0].price + (1 - asks[0].price)) / 2 if bids and asks else None
        return OrderBook(ticker=ticker, provider="kalshi", bids=bids, asks=asks, mid_price=mid)

    async def get_history(
        self,
        ticker: str,
        since: datetime | None = None,
    ) -> list[Trade]:
        client = await self._get_client()
        params: dict[str, str] = {"limit": "1000", "ticker": ticker}
        if since:
            params["min_ts"] = str(int(since.timestamp()))

        resp = await client.get("/markets/trades", params=params)
        resp.raise_for_status()
        data = resp.json()

        trades: list[Trade] = []
        for t in data.get("trades", []):
            trades.append(
                Trade(
                    ticker=ticker,
                    price=t.get("yes_price", t.get("price", 0)) / 100,
                    quantity=t.get("count", t.get("quantity", 0)),
                    timestamp=datetime.fromisoformat(t["created_time"]),
                    side=t.get("taker_side"),
                )
            )
        return trades

    async def get_resolved(
        self,
        since: datetime | None = None,
    ) -> list[ResolvedMarket]:
        client = await self._get_client()
        params: dict[str, str] = {"limit": "200", "status": "settled"}
        if since:
            params["min_close_ts"] = str(int(since.timestamp()))

        resp = await client.get("/markets", params=params)
        resp.raise_for_status()
        data = resp.json()

        results: list[ResolvedMarket] = []
        for m in data.get("markets", []):
            result = m.get("result", "")
            if result not in ("yes", "no"):
                continue
            results.append(
                ResolvedMarket(
                    ticker=m["ticker"],
                    title=m.get("title", m["ticker"]),
                    provider="kalshi",
                    final_price=m.get("last_price", m.get("yes_ask", 50)) / 100,
                    resolution=result == "yes",
                    resolved_at=datetime.fromisoformat(m["close_time"]),
                )
            )
        return results

    @staticmethod
    def _parse_market(m: dict) -> Market:
        status_raw = m.get("status", "open")
        if status_raw == "settled":
            status = "resolved"
        elif status_raw in ("closed", "halted"):
            status = "closed"
        else:
            status = "open"

        result = m.get("result")
        resolution = None
        if result == "yes":
            resolution = True
        elif result == "no":
            resolution = False

        price = m.get("last_price", m.get("yes_ask", m.get("yes_bid", 50)))

        expiry = None
        if m.get("expiration_time"):
            expiry = datetime.fromisoformat(m["expiration_time"])
        elif m.get("close_time"):
            expiry = datetime.fromisoformat(m["close_time"])

        return Market(
            ticker=m["ticker"],
            title=m.get("title", m["ticker"]),
            provider="kalshi",
            current_price=price / 100,
            volume=m.get("volume", 0),
            expiry=expiry,
            status=status,
            resolution=resolution,
        )
