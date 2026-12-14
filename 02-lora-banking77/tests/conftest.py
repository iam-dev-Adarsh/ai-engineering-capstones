import sys
from pathlib import Path

# tests import the project's modules directly, same way a teammate would
sys.path.insert(0, str(Path(__file__).parent.parent))
