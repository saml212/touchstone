"""Unit tests for the minimal inventory example."""

from __future__ import annotations

import unittest
from datetime import date

from inventory import Warehouse


class WarehouseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.today = date(2026, 6, 1)
        self.wh = Warehouse()
        self.wh.receive("L-old", "SKU-1", 5, date(2026, 5, 1))
        self.wh.receive("L-soon", "SKU-1", 4, date(2026, 6, 10))
        self.wh.receive("L-later", "SKU-1", 6, date(2026, 7, 1))

    def test_skips_expired_lots_and_allocates_earliest_first(self) -> None:
        self.assertEqual(self.wh.available("SKU-1", self.today), 10)
        order = self.wh.reserve("O-1", "SKU-1", 6, self.today)
        self.assertEqual(order.allocations, [("L-soon", 4), ("L-later", 2)])
        self.assertEqual(self.wh.available("SKU-1", self.today), 4)

    def test_cancel_releases_stock_but_shipped_cannot_cancel(self) -> None:
        self.wh.reserve("O-1", "SKU-1", 4, self.today)
        self.wh.cancel("O-1")
        self.assertEqual(self.wh.available("SKU-1", self.today), 10)
        self.wh.reserve("O-2", "SKU-1", 3, self.today)
        self.wh.ship("O-2")
        with self.assertRaises(ValueError):
            self.wh.cancel("O-2")


if __name__ == "__main__":
    unittest.main()
