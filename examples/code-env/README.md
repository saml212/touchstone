# Inventory library

Small warehouse inventory and order module in `/app/inventory.py`.

Run tests:

    python3 -m unittest -v

Rules:

- Lots are consumed in earliest-expiry order; expired lots cannot be shipped.
- An order cannot reserve more than available unexpired stock.
- Cancelling a reserved order releases its stock; shipped orders cannot be cancelled.
