"""Clean re-export helper for numeric-prefixed pipeline scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_m3 = _load("m03", "03_build_master_feature_table.py")
_m4 = _load("m04", "04_train_validate_models.py")

engineer_gee_features = _m3.engineer_gee_features
apply_eqm_additive = _m4.apply_eqm_additive
apply_eqm_multiplicative = _m4.apply_eqm_multiplicative
