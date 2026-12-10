"""Bundled setups must not connect a new microscope to somebody's UniteLabs cloud tenant."""
import glob
import json
import os

import imswitch

SETUPS = os.path.join(os.path.dirname(imswitch.__file__), "_data", "user_defaults",
                      "imcontrol_setups")


def test_no_bundled_setup_has_a_cloud_endpoint():
    offenders = []
    for path in glob.glob(os.path.join(SETUPS, "*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                sila2 = json.load(f).get("sila2") or {}
        except ValueError:
            continue
        if sila2.get("cloudEndpoint"):
            offenders.append(os.path.basename(path))
    assert offenders == []
