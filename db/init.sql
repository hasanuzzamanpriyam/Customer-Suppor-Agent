CREATE TABLE orders  (order_id TEXT PRIMARY KEY, status TEXT NOT NULL, carrier TEXT, eta DATE);
CREATE TABLE tickets (ticket_id TEXT PRIMARY KEY, subject TEXT NOT NULL, status TEXT NOT NULL);
CREATE TABLE handoffs (
    thread_id   TEXT PRIMARY KEY,
    question    TEXT NOT NULL,
    reason      TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at TIMESTAMPTZ
);

INSERT INTO orders VALUES
  ('1042', 'shipped', 'UPS', '2026-11-28'), ('1043', 'processing', NULL, NULL),
  ('1044', 'delivered', 'DHL', '2026-11-20'), ('1045', 'cancelled', NULL, NULL);
INSERT INTO tickets VALUES
  ('T-2001', 'Item arrived damaged', 'open'), ('T-2002', 'Change delivery address', 'resolved');
