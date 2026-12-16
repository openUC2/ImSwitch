"""Pending large binaries of the server (IMPLEMENTATION.md 5.6).

unitelabs-sila 0.14 keeps every binary above 2 MiB in memory for 60 s and deletes it only
when a client asks for it after expiry, so values nobody downloads leak. ``janitor`` deletes
expired values; ``pending_bytes`` lets the fetch commands refuse with TransferBacklogFull.
Internal API (this module only): BinaryTransferHandler._binaries.
"""
import time


def _store(server) -> dict:
    handler = getattr(server, "binary_transfer_handler", None)
    return getattr(handler, "_binaries", {}) if handler is not None else {}


def pending_bytes(server) -> int:
    if server is None:
        return 0
    return sum(int(getattr(b, "size", 0) or 0) for b in list(_store(server).values()))


def janitor(server) -> int:
    """Delete expired binaries; the number deleted."""
    if server is None:
        return 0
    store, now, n = _store(server), time.monotonic(), 0
    for key, b in list(store.items()):
        if now - float(getattr(b, "created_at", now)) > float(getattr(b, "valid_for", 60)):
            store.pop(key, None)
            n += 1
    return n
