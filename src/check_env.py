"""
Environment check — run this FIRST, before any pipeline script.

Answers the only question that matters when several Pythons are installed:
which interpreter is VS Code actually running, and does it have the packages?

Run it with the green play button in VS Code, not from a terminal — that way it
reports the interpreter VS Code will use for the real scripts.
"""
import sys
from pathlib import Path

print("=" * 66)
print("interpreter :", sys.executable)
print("version     :", sys.version.split()[0])
print("=" * 66)

# The venv lives in the repo root as .venv ; this file is in src/
expected = Path(__file__).resolve().parent.parent / ".venv"
running_in_venv = str(expected).lower() in sys.executable.lower()

if running_in_venv:
    print("OK  running inside the project venv")
else:
    print("WARNING  not running in the project venv")
    print(f"         expected something under: {expected}")
    print("         Ctrl+Shift+P -> Python: Select Interpreter -> .\\.venv\\Scripts\\python.exe")

if sys.version_info < (3, 9):
    print(f"WARNING  Python {sys.version.split()[0]} is too old — need 3.9+")

print("-" * 66)
missing = []
for mod, why in [
    ("duckdb",       "p1  — scans the 3.8 GB Part D file"),
    ("pandas",       "all scripts"),
    ("numpy",        "all scripts"),
    ("sklearn",      "p4, p8 — K-Means, Decision Tree, Random Forest"),
    ("scipy",        "p4 — Ward dendrogram"),
    ("matplotlib",   "all figures"),
    ("openpyxl",     "p10 — the Excel workbook"),
]:
    try:
        __import__(mod)
        print(f"  OK       {mod:<12} {why}")
    except ImportError:
        missing.append(mod)
        print(f"  MISSING  {mod:<12} {why}")

print("-" * 66)
if missing:
    print("Install the missing packages into THIS interpreter:")
    print(f'  "{sys.executable}" -m pip install -r requirements.txt')
    print("\nUsing the full path above guarantees it installs where you need it,")
    print("rather than into whichever python happens to be first on PATH.")
else:
    print("All dependencies present.")
    print("\nNext: run p8_model.py — it works off the data in this repo and takes one to two minutes.")
print("=" * 66)
