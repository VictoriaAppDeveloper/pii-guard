"""Allow the same CLI to run via the active Python interpreter."""

from pii_guard.cli import main

raise SystemExit(main())
