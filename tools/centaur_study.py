"""Compatibility entry point for minimaster.character.studies.centaur_study."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minimaster.character.studies.centaur_study import *  # noqa: F401,F403

if __name__ == "__main__":
    main()
