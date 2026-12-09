"""Minimal warehouse inventory and order fulfillment library."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass
class Lot:
    lot_id: str
    sku: str
    qty: int
    expires: date


@dataclass
class Order:
    order_id: str
    sku: str
    qty: int
    status: str = "reserved"
    allocations: list[tuple[str, int]] = field(default_factory=list)


class Warehouse:
    def __init__(self) -> None:
        self.lots: list[Lot] = []
        self.orders: dict[str, Order] = {}

    def receive(self, lot_id: str, sku: str, qty: int, expires: date) -> None:
        if qty <= 0:
            raise ValueError("quantity must be positive")
        self.lots.append(Lot(lot_id, sku, qty, expires))

    def available(self, sku: str, today: date) -> int:
        return sum(lot.qty for lot in self.lots if lot.sku == sku and lot.expires >= today)

    def reserve(self, order_id: str, sku: str, qty: int, today: date) -> Order:
        if order_id in self.orders:
            raise ValueError(f"duplicate order: {order_id}")
        if qty <= 0 or qty > self.available(sku, today):
            raise ValueError(f"insufficient unexpired stock for {sku}")
        eligible = sorted(
            (lot for lot in self.lots if lot.sku == sku and lot.expires >= today and lot.qty > 0),
            key=lambda lot: (lot.expires, lot.lot_id),
        )
        remaining, allocations = qty, []
        for lot in eligible:
            take = min(lot.qty, remaining)
            lot.qty -= take
            allocations.append((lot.lot_id, take))
            remaining -= take
            if remaining == 0:
                break
        order = Order(order_id, sku, qty, status="reserved", allocations=allocations)
        self.orders[order_id] = order
        return order

    def ship(self, order_id: str) -> Order:
        order = self.orders[order_id]
        if order.status != "reserved":
            raise ValueError(f"cannot ship order in status {order.status}")
        order.status = "shipped"
        return order

    def cancel(self, order_id: str) -> Order:
        order = self.orders[order_id]
        if order.status != "reserved":
            raise ValueError(f"cannot cancel order in status {order.status}")
        by_id = {lot.lot_id: lot for lot in self.lots}
        for lot_id, qty in order.allocations:
            by_id[lot_id].qty += qty
        order.allocations.clear()
        order.status = "cancelled"
        return order
