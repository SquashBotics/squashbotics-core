import sys

from .cli import main

if __name__ == "__main__":       # (not when a spawned process, e.g. the localizer, imports this)
    sys.exit(main())
