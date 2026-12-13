"""Compatibility entry point for minimaster.character.studies.scale_relief."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimaster.character.studies.scale_relief import *  # noqa: F401,F403
