import sys
from pathlib import Path

# szukaj katalogu głównego projektu (tam, gdzie leży pyproject.toml), w górę od bieżącego katalogu
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT))