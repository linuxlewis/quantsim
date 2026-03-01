"""Structured output helpers — JSON (default) and rich table display."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

console = Console()


def to_json(data: list[BaseModel] | BaseModel | dict[str, Any]) -> str:
    """Serialize pydantic models or dicts to JSON string."""
    if isinstance(data, list):
        return json.dumps([_to_dict(item) for item in data], indent=2, default=str)
    return json.dumps(_to_dict(data), indent=2, default=str)


def _to_dict(obj: BaseModel | dict[str, Any]) -> dict[str, Any]:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    return obj


def print_json(data: list[BaseModel] | BaseModel | dict[str, Any]) -> None:
    """Print JSON to stdout."""
    console.print(to_json(data), highlight=False)


def print_table(
    rows: list[BaseModel] | list[dict[str, Any]],
    *,
    title: str | None = None,
    columns: list[str] | None = None,
) -> None:
    """Print a rich table from a list of pydantic models or dicts."""
    if not rows:
        console.print("[dim]No data[/dim]")
        return

    dicts = [_to_dict(r) for r in rows]
    cols = columns or list(dicts[0].keys())

    table = Table(title=title, show_lines=False)
    for col in cols:
        table.add_column(col, overflow="fold")

    for row in dicts:
        table.add_row(*(str(row.get(c, "")) for c in cols))

    console.print(table)


def print_model_table(model: BaseModel, *, title: str | None = None) -> None:
    """Print a single model as a two-column key/value table."""
    table = Table(title=title, show_lines=False)
    table.add_column("Field", style="bold")
    table.add_column("Value")

    for key, value in model.model_dump(mode="json").items():
        table.add_row(key, str(value))

    console.print(table)
