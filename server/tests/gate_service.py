"""Test-only pause **after** a real supervisor transaction has closed."""

import sys
import time
from contextlib import contextmanager

from airm.db import Store
from airm.supervisor import supervise


class Gate(Store):
    @contextmanager
    def tx(self, write=False, *, migrate=False):
        should_wait = False
        with super().tx(write, migrate=migrate) as db:
            yield db
            if write and not (self.root / "gate").exists():
                row = db.execute("SELECT * FROM runs WHERE run_id=?", (sys.argv[1],)).fetchone()
                should_wait = row and row[sys.argv[3]] is not None
        if should_wait:
            (self.root / "gate").touch()
            deadline = time.monotonic() + 20
            while not (self.root / "resume").exists() and time.monotonic() < deadline:
                time.sleep(0.02)


if __name__ == "__main__":
    supervise(Gate(Store.configured().root), sys.argv[1], sys.argv[2])
