"""Use DC01's private binding, CLI, pool and exposure checks without importing the evaluator."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from br_run import study
from dc_run import engine

if __name__ == '__main__':
    with patch.object(engine, 's', study):
        engine.main()
