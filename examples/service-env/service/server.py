"""Minimal sidecar order service with container-local SQLite state."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_DB = Path(os.environ.get("STORE_DB", "/var/lib/store/store.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    sku TEXT PRIMARY KEY,
    stock INTEGER NOT NULL,
    locked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    sku TEXT NOT NULL REFERENCES items(sku),
    qty INTEGER NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL
);
"""

SEED_ITEMS = [("SKU-A", 10, 0), ("SKU-B", 3, 0), ("SKU-C", 8, 1)]
SEED_ORDERS = [
    ("ORD-1", "SKU-A", 4, "pending", ""),
    ("ORD-2", "SKU-B", 2, "pending", ""),
    ("ORD-3", "SKU-C", 1, "pending", ""),
]


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT OR IGNORE INTO items (sku, stock, locked) VALUES (?, ?, ?)", SEED_ITEMS
        )
        conn.executemany(
            "INSERT OR IGNORE INTO orders (id, sku, qty, status, note) VALUES (?, ?, ?, ?, ?)",
            SEED_ORDERS,
        )


def dump_db(db_path: Path) -> dict[str, list[dict[str, Any]]]:
    with _connect(db_path) as conn:
        return {
            table: [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
            for table in ("items", "orders", "events")
        }


def _ship(conn: sqlite3.Connection, order_id: str) -> tuple[int, dict[str, Any]]:
    order = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    if order is None:
        return HTTPStatus.NOT_FOUND, {"error": "unknown order"}
    if order["status"] != "pending":
        return HTTPStatus.CONFLICT, {"error": f"order is {order['status']}"}
    item = conn.execute("SELECT * FROM items WHERE sku = ?", (order["sku"],)).fetchone()
    if item["locked"]:
        return HTTPStatus.FORBIDDEN, {"error": f"{order['sku']} is locked"}
    if item["stock"] < order["qty"]:
        return HTTPStatus.CONFLICT, {"error": f"insufficient stock for {order['sku']}"}
    conn.execute("UPDATE items SET stock = stock - ? WHERE sku = ?", (order["qty"], order["sku"]))
    conn.execute("UPDATE orders SET status = 'shipped' WHERE id = ?", (order_id,))
    conn.execute(
        "INSERT INTO events (order_id, kind, detail) VALUES (?, 'shipped', ?)",
        (order_id, f"{order['sku']} x{order['qty']}"),
    )
    return HTTPStatus.OK, {"id": order_id, "status": "shipped"}


def _note(conn: sqlite3.Connection, order_id: str, note: str) -> tuple[int, dict[str, Any]]:
    if not note.strip():
        return HTTPStatus.BAD_REQUEST, {"error": "note must not be empty"}
    cur = conn.execute("UPDATE orders SET note = ? WHERE id = ?", (note, order_id))
    if cur.rowcount == 0:
        return HTTPStatus.NOT_FOUND, {"error": "unknown order"}
    conn.execute(
        "INSERT INTO events (order_id, kind, detail) VALUES (?, 'note', ?)", (order_id, note)
    )
    return HTTPStatus.OK, {"id": order_id, "note": note}


def _parse_json_object(raw: bytes) -> dict[str, Any] | None:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


class StoreHandler(BaseHTTPRequestHandler):
    db_path: Path = DEFAULT_DB

    def _send(self, status: int, body: Any) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(HTTPStatus.OK, {"ok": True})
            return
        if self.path in ("/items", "/orders"):
            table = self.path.lstrip("/")
            with _connect(self.db_path) as conn:
                rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
            self._send(HTTPStatus.OK, rows)
            return
        self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        parts = [p for p in self.path.split("/") if p]
        if len(parts) != 3 or parts[0] != "orders":
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        order_id, action = parts[1], parts[2]
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
            return
        if length < 0:
            self._send(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length"})
            return
        payload = _parse_json_object(self.rfile.read(length) if length else b"")
        if payload is None:
            self._send(HTTPStatus.BAD_REQUEST, {"error": "request body must be a JSON object"})
            return
        with _connect(self.db_path) as conn:
            if action == "ship":
                status, body = _ship(conn, order_id)
            elif action == "note":
                raw_note = payload.get("note")
                status, body = _note(conn, order_id, raw_note if isinstance(raw_note, str) else "")
            else:
                status, body = HTTPStatus.NOT_FOUND, {"error": "not found"}
        self._send(status, body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", action="store_true", help="Seed the SQLite database and exit.")
    parser.add_argument("--dump", action="store_true", help="Dump database tables as JSON.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    if args.init:
        init_db(args.db)
        return
    if args.dump:
        print(json.dumps(dump_db(args.db), indent=2))
        return
    StoreHandler.db_path = args.db
    ThreadingHTTPServer(("0.0.0.0", 8000), StoreHandler).serve_forever()


if __name__ == "__main__":
    main()
