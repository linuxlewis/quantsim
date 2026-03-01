"""Polymarket CLOB API client."""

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

BASE_URL = "https://clob.polymarket.com"
GAMMA_URL = "https://gamma-api.polymarket.com"


class PolymarketProvider:
    """Async client for the Polymarket CLOB API."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("POLY_API_KEY", "")
        self._clob_client: httpx.AsyncClient | None = None
        self._gamma_client: httpx.AsyncClient | None = None

    async def _get_clob_client(self) -> httpx.AsyncClient:
        if self._clob_client is None or self._clob_client.is_closed:
            headers: dict[str, str] = {"Accept": "application/json"}
            if self.api_key:
                headers["POLY_API_KEY"] = self.api_key
            self._clob_client = httpx.AsyncClient(
                base_url=BASE_URL,
                headers=headers,
                timeout=30.0,
            )
        return self._clob_client

    async def _get_gamma_client(self) -> httpx.AsyncClient:
        if self._gamma_client is None or self._gamma_client.is_closed:
            self._gamma_client = httpx.AsyncClient(
                base_url=GAMMA_URL,
                headers={"Accept": "application/json"},
                timeout=30.0,
            )
        return self._gamma_client

    async def close(self) -> None:
        for client in (self._clob_client, self._gamma_client):
            if client and not client.is_closed:
                await client.aclose()

    async def list_markets(
        self,
        category: str | None = None,
        query: str | None = None,
    ) -> list[Market]:
        client = await self._get_gamma_client()
        params: dict[str, str] = {"limit": "100", "active": "true", "closed": "false"}
        if category:
            params["tag"] = category
        if query:
            params["query"] = query

        resp = await client.get("/markets", params=params)
        resp.raise_for_status()
        data = resp.json()

        markets: list[Market] = []
        for m in data if isinstance(data, list) else data.get("markets", []):
            parsed = self._parse_gamma_market(m)
            if parsed:
                markets.append(parsed)
        return markets

    async def get_market(self, ticker: str) -> Market:
        # Try CLOB first for token-level data
        client = await self._get_clob_client()
        resp = await client.get(f"/markets/{ticker}")
        resp.raise_for_status()
        data = resp.json()

        return Market(
            ticker=ticker,
            title=data.get("question", ticker),
            provider="polymarket",
            current_price=float(data.get("price", data.get("best_ask", 0.5))),
            volume=float(data.get("volume", 0)),
            expiry=_parse_ts(data.get("end_date_iso") or data.get("expiration")),
            status=self._clob_status(data),
            resolution=data.get("resolution") if "resolution" in data else None,
        )

    async def get_orderbook(self, ticker: str) -> OrderBook:
        client = await self._get_clob_client()
        resp = await client.get(f"/book", params={"token_id": ticker})
        resp.raise_for_status()
        data = resp.json()

        bids = [
            OrderBookLevel(price=float(lvl["price"]), quantity=float(lvl["size"]))
            for lvl in data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(lvl["price"]), quantity=float(lvl["size"]))
            for lvl in data.get("asks", [])
        ]
        mid = (bids[0].price + asks[0].price) / 2 if bids and asks else None
        return OrderBook(ticker=ticker, provider="polymarket", bids=bids, asks=asks, mid_price=mid)

    async def get_history(
        self,
        ticker: str,
        since: datetime | None = None,
    ) -> list[Trade]:
        client = await self._get_clob_client()
        params: dict[str, str] = {"market": ticker, "limit": "500"}
        if since:
            params["startTs"] = str(int(since.timestamp()))

        resp = await client.get("/trades", params=params)
        resp.raise_for_status()
        data = resp.json()

        trades: list[Trade] = []
        for t in data if isinstance(data, list) else data.get("trades", []):
            trades.append(
                Trade(
                    ticker=ticker,
                    price=float(t.get("price", 0)),
                    quantity=float(t.get("size", t.get("amount", 0))),
                    timestamp=datetime.fromtimestamp(int(t.get("timestamp", 0))),
                    side=t.get("side"),
                )
            )
        return trades

    async def get_resolved(
        self,
        since: datetime | None = None,
    ) -> list[ResolvedMarket]:
        client = await self._get_gamma_client()
        params: dict[str, str] = {"limit": "200", "closed": "true", "resolved": "true"}

        resp = await client.get("/markets", params=params)
        resp.raise_for_status()
        data = resp.json()

        results: list[ResolvedMarket] = []
        items = data if isinstance(data, list) else data.get("markets", [])
        for m in items:
            resolution_raw = m.get("resolution", m.get("outcome"))
            if resolution_raw is None:
                continue

            resolution = str(resolution_raw).lower() in ("yes", "true", "1")
            price_str = m.get("outcomePrices", m.get("last_price", "0.5"))
            if isinstance(price_str, str) and price_str.startswith("["):
                import json
                prices = json.loads(price_str)
                final_price = float(prices[0]) if prices else 0.5
            else:
                final_price = float(price_str) if price_str else 0.5

            resolved_at = _parse_ts(m.get("end_date_iso") or m.get("closed_time"))

            if resolved_at and (since is None or resolved_at >= since):
                results.append(
                    ResolvedMarket(
                        ticker=str(m.get("condition_id", m.get("id", ""))),
                        title=m.get("question", m.get("title", "")),
                        provider="polymarket",
                        final_price=max(0, min(1, final_price)),
                        resolution=resolution,
                        resolved_at=resolved_at,
                    )
                )
        return results

    @staticmethod
    def _parse_gamma_market(m: dict) -> Market | None:
        price_str = m.get("outcomePrices", m.get("price"))
        if price_str is None:
            return None

        if isinstance(price_str, str) and price_str.startswith("["):
            import json
            prices = json.loads(price_str)
            price = float(prices[0]) if prices else 0.5
        else:
            price = float(price_str)

        return Market(
            ticker=str(m.get("condition_id", m.get("id", ""))),
            title=m.get("question", m.get("title", "")),
            provider="polymarket",
            current_price=max(0, min(1, price)),
            volume=float(m.get("volume", m.get("volumeNum", 0))),
            expiry=_parse_ts(m.get("end_date_iso")),
            status="open" if m.get("active") else "closed",
            resolution=None,
        )

    @staticmethod
    def _clob_status(data: dict) -> str:
        if data.get("resolved"):
            return "resolved"
        if data.get("closed") or data.get("active") is False:
            return "closed"
        return "open"


def _parse_ts(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
