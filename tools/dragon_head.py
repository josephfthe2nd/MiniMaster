"""Compatibility entry point for minimaster.character.studies.dragon_head."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimaster.character.studies.dragon_head import *  # noqa: F401,F403
