"""The definition snapshot test (IMPLEMENTATION.md step 13).

1. Every feature the server serves equals its ``fdl/*.sila.xml`` structurally: identifiers,
   types, constraints, Set values, errors, observability. Startup values are compared against
   the values of this setup, not the FRAME example values in the files.
2. No observable command returns or streams a Binary without a MaximalLength of at most
   2 MiB (a larger binary in an observable result expires 60 s after the command ends).
3. The 4 standard features are the sila_base files (checked against a hash, because the
   generator copies them byte for byte).
"""
import hashlib
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("sila")

from imswitch.imcontrol._test.unit.sila2_fakes import FakeMaster  # noqa: E402
from imswitch.imcontrol.controller.controllers.sila2.io.config import load_policy  # noqa: E402
from imswitch.imcontrol.controller.controllers.sila2.server import loader  # noqa: E402
from imswitch.imcontrol.controller.controllers.sila2.server.app import build_features  # noqa
from imswitch.imcontrol.controller.controllers.sila2.server.context import (  # noqa: E402
    ServerContext)
from imswitch.imcontrol.model.SetupInfo import SiLA2Info  # noqa: E402

NS = "{http://www.sila-standard.org}"
STANDARD_SHA256 = {   # sila_base, unchanged (UniteLabs hand-over: byte-identical)
    "LabwareTransferSiteController":
        "0e6c035612b70430dcdd00d07cbe9c6a0ce582cc441a79e08fc3cf908d04f20e",
    "LockController": "59a7dcbe9c64ee882081fdb1ffe3ed445b7821a906cf29b8c7bfb5242e99319f",
    "CancelController": "d1ac2002e1ff38f752debe59c667ebd2a9a6a65c0a11664643f83d33ad60a7e4",
    "SimulationController": "f96abd91e60cef32cdf8d515665f5f3d53b9018d9f4799ceae7d81d86c04a543",
}


def _canonical(element) -> tuple:
    """A comparable form: tag, attributes (MaturityLevel defaults to Draft), whitespace-
    collapsed text, children; comments dropped. Two serializer details of unitelabs-sila are
    not structure and are normalised: it writes the errors before the data types (the
    feature's top-level definitions are sorted here) and re-wraps descriptions at hyphens
    (descriptions are compared without whitespace)."""
    tag = element.tag.replace(NS, "") if isinstance(element.tag, str) else None
    attrs = {k: v for k, v in element.attrib.items() if "schemaLocation" not in k}
    if tag == "Feature":
        attrs.setdefault("MaturityLevel", "Draft")
    text = " ".join((element.text or "").split())
    if tag == "Description":
        text = "".join(text.split())
    if tag in ("MinimalInclusive", "MaximalInclusive", "MinimalExclusive",
               "MaximalExclusive", "Factor") and text:
        text = repr(float(text))
    children = [_canonical(c) for c in element if isinstance(c.tag, str)]
    if tag == "Feature":
        head = [c for c in children if c[0] in ("Identifier", "DisplayName", "Description")]
        rest = sorted((c for c in children if c not in head), key=lambda c: (c[0], c[3][0]))
        children = head + rest
    return (tag, tuple(sorted(attrs.items())), text, tuple(children))


def _xml(feature) -> str:
    from sila.framework.fdl import Serializer
    return Serializer.serialize(feature.serialize)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("sila"))
    ctx = ServerContext(FakeMaster(), load_policy(SiLA2Info()), config_dir=d, data_dir=d)
    return ctx, build_features(ctx)


def test_seventeen_features(served):
    _, features = served
    assert len(features) == 17


@pytest.mark.parametrize("identifier", loader.CUSTOM + tuple(loader.STANDARD))
def test_served_definition_equals_the_contract(served, identifier):
    ctx, features = served
    with open(loader.fdl_path(identifier), encoding="utf-8") as f:
        contract = f.read()
    if identifier not in loader.STANDARD:
        contract, _ = loader.apply_startup_values(contract, ctx.startup)
    want = _canonical(ET.fromstring(contract.encode()))
    got = _canonical(ET.fromstring(_xml(features[identifier]).encode()))
    assert got == want


def _binaries_without_bound(data_type, path, out, seen=()):
    from sila.framework import data_types as dt
    name = getattr(data_type, "__name__", "")
    if data_type in seen:
        return
    seen = seen + (data_type,)
    if isinstance(data_type, type) and issubclass(data_type, dt.Constrained):
        inner = data_type.data_type
        if isinstance(inner, type) and issubclass(inner, dt.Binary):
            bound = [c.value for c in data_type.constraints
                     if type(c).__name__ == "MaximalLength"]
            if not bound or int(getattr(bound[0], "value", bound[0])) > 2 ** 21:
                out.append(path)
            return
        return _binaries_without_bound(inner, path, out, seen)
    if isinstance(data_type, type) and issubclass(data_type, dt.Binary):
        out.append(path)
        return
    if isinstance(data_type, type) and issubclass(data_type, dt.List):
        return _binaries_without_bound(data_type.data_type, path + "[]", out, seen)
    if isinstance(data_type, type) and issubclass(data_type, dt.Structure):
        for ident, element in data_type.elements.items():
            _binaries_without_bound(element.data_type, f"{path}.{ident}", out, seen)
        return
    if isinstance(data_type, type) and issubclass(data_type, dt.Custom):
        _binaries_without_bound(data_type.data_type, f"{path}<{name}>", out, seen)


def test_observable_commands_carry_no_unbounded_binary(served):
    _, features = served
    bad = []
    for identifier, feature in features.items():
        for cmd in feature.commands.values():
            if not hasattr(cmd, "intermediate_responses"):
                continue
            for kind, table in (("Response", cmd.responses),
                                ("Intermediate", cmd.intermediate_responses)):
                for ident, element in table.items():
                    _binaries_without_bound(element.data_type,
                                            f"{identifier}.{cmd.identifier}.{kind}.{ident}", bad)
    assert bad == []


def test_standard_features_are_unchanged():
    """The 4 org.silastandard files stay the sila_base files: schedulers match them by
    identifier. Refresh the hashes only from a sila_base checkout (SILA_BASE=... build.py)."""
    for identifier, digest in STANDARD_SHA256.items():
        with open(loader.fdl_path(identifier), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == digest, identifier
