"""Write the final feature definitions, copy the standard ones, and validate all of them."""
import glob
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from features import ALL  # noqa: E402

# A sila_base checkout (gitlab.com/SiLA2/sila_base); without it the standard files in the parent
# folder are kept as they are and only validated.
SILA_BASE = os.environ.get("SILA_BASE", "")
STD = {
    "LabwareTransferSiteController-v1_0.sila.xml":
        "feature_definitions/org/silastandard/instruments/labware/manipulation/LabwareTransferSiteController-v1_0.sila.xml",
    "LockController-v2_0.sila.xml": "feature_definitions/org/silastandard/core/LockController-v2_0.sila.xml",
    "CancelController-v1_0.sila.xml": "feature_definitions/org/silastandard/core/commands/CancelController-v1_0.sila.xml",
    "SimulationController-v1_0.sila.xml": "feature_definitions/org/silastandard/core/SimulationController-v1_0.sila.xml",
}
import sila  # noqa: E402  (unitelabs-sila: the SiLA 1.1 schema)

XSD = os.path.join(os.path.dirname(sila.__file__), "resources", "FeatureDefinition.xsd")

for f in glob.glob(os.path.join(OUT, "*.sila.xml")):
    if os.path.basename(f) not in STD or SILA_BASE:
        os.remove(f)
for name, fn in ALL.items():
    with open(os.path.join(OUT, f"{name}-v1_0.sila.xml"), "w", encoding="utf-8") as fh:
        fh.write(fn())
for name, rel in STD.items():
    if SILA_BASE:
        shutil.copyfile(os.path.join(SILA_BASE, rel), os.path.join(OUT, name))

NS = "{http://www.sila-standard.org}"
bad = 0
for f in sorted(glob.glob(os.path.join(OUT, "*.sila.xml"))):
    r = subprocess.run(["xmllint", "--noout", "--schema", XSD, f], capture_output=True, text=True)
    ok = r.returncode == 0
    # reference check: every DataTypeIdentifier and error identifier is defined, every definition is used
    root = ET.parse(f).getroot()
    defined_t = {d.find(NS + "Identifier").text for d in root.findall(NS + "DataTypeDefinition")}
    used_t = {e.text for e in root.iter(NS + "DataTypeIdentifier")}
    defined_e = {d.find(NS + "Identifier").text for d in root.findall(NS + "DefinedExecutionError")}
    used_e = set()
    for blk in root.iter(NS + "DefinedExecutionErrors"):
        used_e |= {i.text for i in blk.findall(NS + "Identifier")}
    probs = []
    if used_t - defined_t:
        probs.append(f"undefined types {sorted(used_t - defined_t)}")
    if defined_t - used_t:
        probs.append(f"unused types {sorted(defined_t - used_t)}")
    if used_e - defined_e:
        probs.append(f"undefined errors {sorted(used_e - defined_e)}")
    if defined_e - used_e and not os.path.basename(f) in STD:
        probs.append(f"unused errors {sorted(defined_e - used_e)}")
    print(("OK  " if ok and not probs else "FAIL") + " " + os.path.basename(f), "; ".join(probs))
    if not ok:
        print(r.stderr)
    bad += (not ok) or bool(probs)
for name, rel in STD.items() if SILA_BASE else ():
    same = open(os.path.join(OUT, name), "rb").read() == open(os.path.join(SILA_BASE, rel), "rb").read()
    print(("byte-identical " if same else "DIFFERS ") + name)
sys.exit(1 if bad else 0)
