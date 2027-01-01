"""Test setup: run fully offline (no Gemini, no DeepFace download)."""
import os
import sys
from pathlib import Path

os.environ["GEMINI_API_KEY"] = ""
os.environ["FACIAL_ENABLED"] = "false"
os.environ.setdefault("LOG_LEVEL", "WARNING")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
