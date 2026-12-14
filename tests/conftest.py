"""Shared test setup. Tests that need the SkillCorner open data skip cleanly when it is absent, so
the suite never errors on a bare clone. The package finds the data through TRACKVIZ_DATA, which
defaults here to the repo's `data/` symlink whatever the working directory. Triton's FP fusion
defaults to on unless the environment sets it: the GPU tests pass with it, and left unset Triton
3.9 warns that 3.10 turns it off."""
import os
import pathlib

import pytest

DATA_DIR = pathlib.Path(os.environ.get("TRACKVIZ_DATA",
                                       pathlib.Path(__file__).resolve().parents[1] / "data"))
os.environ.setdefault("TRACKVIZ_DATA", str(DATA_DIR))
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

requires_data = pytest.mark.skipif(not (DATA_DIR / "matches").is_dir(),
                                   reason="SkillCorner open data not present")
