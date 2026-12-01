"""Allow `python -m smerkil` (handy before the console script is on PATH)."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())