"""Generate and verify the complete paper-workflow figure bundle."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
commands = [
    [sys.executable, str(ROOT / "code" / "generate_paper_workflow_figures.py")],
    [sys.executable, str(ROOT / "scripts" / "verify_paper_workflow_figures.py")],
]
for command in commands:
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode:
        raise SystemExit(completed.returncode)
