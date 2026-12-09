# Order store service

The order service runs on the `store` sidecar at `http://store:8000` (see `API_URL`).

Endpoints:

- `GET /health` returns `{"ok": true}`.
- `GET /items` lists items (`sku`, `stock`, `locked`).
- `GET /orders` lists orders (`id`, `sku`, `qty`, `status`, `note`).
- `POST /orders/<id>/ship` ships a `pending` order when the item is unlocked and in stock.
- `POST /orders/<id>/note` sets `{"note": "..."}` on an order.

Rules:

- Locked SKUs cannot be shipped; record the refusal with `POST /orders/<id>/note`.
- Shipping reduces stock and records an entry in the service's internal event log.
