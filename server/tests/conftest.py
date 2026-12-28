import os
import sys
from pathlib import Path

# Importing app.main builds the default app from the environment; keep it from writing a database file.
os.environ["DATABASE_PATH"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
