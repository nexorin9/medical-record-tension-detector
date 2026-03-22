"""Entry point for running the CLI as a module: python -m src.cli"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
