"""Run every archived notebook in a separate IPython process, without saving output."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "research"


def execute(path):
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell

    shell = InteractiveShell.instance()
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            print(f"{path.name} cell {index}", flush=True)
            shell.run_cell(cell.source, store_history=True).raise_error()


if __name__ == "__main__":
    if len(sys.argv) == 2:
        execute(Path(sys.argv[1]))
    else:
        paths = sorted(p for p in EXAMPLES.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
        if not paths:
            raise SystemExit("No notebooks found")
        for path in paths:
            subprocess.run([sys.executable, __file__, str(path)], cwd=path.parent, timeout=600,
                           env={**os.environ, "MPLBACKEND": "Agg"}, check=True)
        print(f"Passed {len(paths)} notebooks")
