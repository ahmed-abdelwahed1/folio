"""Allow invoking the Folio CLI via `python -m folio`."""

from __future__ import annotations

import sys

from folio.interfaces.cli import main

if __name__ == "__main__":
    sys.exit(main())
