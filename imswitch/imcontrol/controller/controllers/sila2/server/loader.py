"""Serve the feature definitions of ``fdl/`` unchanged, with the startup values of this setup.

The 17 ``.sila.xml`` files are the contract (UniteLabs hand-over, DECISIONS.md). Instead of
re-describing them with CDK decorators, the server parses each file with the server-side
handler classes of unitelabs-sila (``Feature.from_definition``) and binds the ImSwitch
handlers to the parsed commands and properties. What clients see is then the contract by
construction; ``GetFeatureDefinition`` re-serialises it (only whitespace differs).

Startup values: each constraint whose value depends on the setup carries the XML comment
``<!-- startup value: <source> -->`` inside its ``<Constraints>``. ``apply_startup_values``
rewrites those constraints from ``StartupValues`` before parsing. The travel-limit
constraints are also recorded (``ConstraintRegistry``) so a travel calibration can replace
their bounds in place on every copy (DP3) with ``set_bounds``.

Internal API of unitelabs-sila 0.14 used here (keep it in this module): the server handler
factories of ``Feature.from_definition`` and ``Constrained.constraints``.
"""
import datetime
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..io.frames import WIDE

NS = "http://www.sila-standard.org"
Q = "{%s}" % NS
FDL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fdl")

CUSTOM = ("DeviceInformationProvider", "InstrumentController", "StageController",
          "ObjectiveController", "CameraController", "IlluminationController",
          "AutofocusController", "PlateController", "TeachingService", "ImagingController",
          "RunDataController", "JobController", "HandoverController")
STANDARD = {"SimulationController": "SimulationController-v1_0.sila.xml",
            "CancelController": "CancelController-v1_0.sila.xml",
            "LabwareTransferSiteController": "LabwareTransferSiteController-v1_0.sila.xml",
            "LockController": "LockController-v2_0.sila.xml"}


def fdl_path(identifier: str) -> str:
    name = STANDARD.get(identifier, f"{identifier}-v1_0.sila.xml")
    return os.path.join(FDL_DIR, name)


@dataclass
class StartupValues:
    """The setup-dependent constraint values (DECISIONS.md, "Parameters with startup
    constraints"). Bounds are (minimum, maximum); µm in the device frame."""
    travel: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        ax: (-WIDE, WIDE) for ax in "XYZ"})
    max_relative_z: float = 100.0
    max_z_offset: float = 200.0
    max_autofocus_range: float = 200.0
    detectors: Sequence[str] = ("none",)
    sources: Sequence[str] = ("none",)
    labware: Sequence[str] = ("none",)
    objective_keys: Sequence[str] = ("1", "2")
    exposure: Tuple[float, float] = (0.01, 10000.0)
    gain: Tuple[float, float] = (0.0, 100.0)
    binnings: Sequence[int] = (1,)
    max_intensity: float = 100.0
    max_light_on_seconds: float = 600.0
    max_edge: int = 4096
    half_well: float = 40000.0
    footprint: Tuple[float, float] = (160000.0, 85480.0)
    max_positions: int = 10000
    max_images: int = 20000
    run_retention: int = 500
    max_export_part: int = 32 * 1024 * 1024

    def span(self, axis: str) -> float:
        lo, hi = self.travel[axis]
        return hi - lo


def _bounds(values: StartupValues, source: str):
    """(minimum, maximum, set, registry kind) for a startup comment; None = keep."""
    s = source.strip()
    rules = (
        ("setup minX/maxX", lambda v: (*v.travel["X"], None, "travel.X")),
        ("setup minY/maxY", lambda v: (*v.travel["Y"], None, "travel.Y")),
        ("setup minZ/maxZ", lambda v: (*v.travel["Z"], None, "travel.Z")),
        ("+/- travel span of X", lambda v: (-v.span("X"), v.span("X"), None, "span.X")),
        ("+/- travel span of Y", lambda v: (-v.span("Y"), v.span("Y"), None, "span.Y")),
        ("+/- sila2.maxRelativeZ", lambda v: (-v.max_relative_z, v.max_relative_z, None, "")),
        ("+/- sila2.maxZOffset", lambda v: (-v.max_z_offset, v.max_z_offset, None, "")),
        ("sila2.maxZOffset", lambda v: (None, v.max_z_offset, None, "")),
        ("sila2.maxAutofocusRange", lambda v: (None, v.max_autofocus_range, None, "")),
        ("detectorsManager names", lambda v: (None, None, list(v.detectors), "")),
        ("lasers (without pump", lambda v: (None, None, list(v.sources), "")),
        ("ExperimentController.getLabwareList", lambda v: (None, None, list(v.labware), "")),
        ("objective.objectiveNames", lambda v: (None, None, list(v.objective_keys), "")),
        ("union of exposure", lambda v: (*v.exposure, None, "")),
        ("union of gain", lambda v: (*v.gain, None, "")),
        ("union of getDetectorSupportedBinnings", lambda v: (None, None,
                                                             [str(b) for b in v.binnings], "")),
        ("highest IntensityCap", lambda v: (None, v.max_intensity, None, "")),
        ("sila2.maxLightOnSeconds", lambda v: (None, v.max_light_on_seconds, None, "")),
        ("longest edge", lambda v: (None, max(64, v.max_edge), None, "")),
        ("half of the largest well pitch", lambda v: (-v.half_well, v.half_well, None, "")),
        ("+/- largest labware footprint length", lambda v: (-v.footprint[0], v.footprint[0],
                                                            None, "")),
        ("+/- largest labware footprint width", lambda v: (-v.footprint[1], v.footprint[1],
                                                           None, "")),
        ("sila2.maxImagesPerRun - 1", lambda v: (None, v.max_images - 1, None, "")),
        ("sila2.maxPositions - 1", lambda v: (None, v.max_positions - 1, None, "")),
        ("sila2.maxPositions", lambda v: (None, v.max_positions, None, "")),
        ("sila2.runRetention", lambda v: (None, v.run_retention, None, "")),
        ("sila2.maxExportPartBytes", lambda v: (None, v.max_export_part, None, "")),
    )
    for prefix, rule in rules:
        if s.startswith(prefix):
            return rule(values)
    raise ValueError(f"Unknown startup value source in the feature definition: {source!r}")


def _text(value) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)


def _rewrite(constraints: ET.Element, lo, hi, values) -> None:
    for child in list(constraints):
        tag = child.tag.replace(Q, "") if isinstance(child.tag, str) else ""
        if lo is not None and tag in ("MinimalInclusive", "MinimalExclusive"):
            child.text = _text(lo)
        elif hi is not None and tag in ("MaximalInclusive", "MaximalElementCount"):
            child.text = _text(hi)
        elif values is not None and tag == "Set":
            for v in list(child):
                child.remove(v)
            for v in values:
                ET.SubElement(child, Q + "Value").text = str(v)


@dataclass
class _Site:
    kind: str          # registry kind, e.g. "travel.X"
    path: List[tuple]  # steps from the feature to the Constrained type


def _walk(element: ET.Element, path: list, sites: list, values: StartupValues) -> None:
    """Rewrite startup constraints below element; record the path of registered ones."""
    tag = element.tag.replace(Q, "") if isinstance(element.tag, str) else ""
    step = None
    ident = element.find(Q + "Identifier")
    if tag in ("Command", "Property", "DataTypeDefinition", "Parameter", "Response",
               "IntermediateResponse", "Element") and ident is not None:
        step = (tag, ident.text)
    elif tag in ("List", "Constrained"):
        step = (tag,)
    here = path + [step] if step else path
    if tag == "Constraints":
        comments = [c for c in element if c.tag is ET.Comment and "startup value:" in c.text]
        for comment in comments:
            lo, hi, choices, kind = _bounds(values, comment.text.split("startup value:", 1)[1])
            _rewrite(element, lo, hi, choices)
            if kind:
                sites.append(_Site(kind, list(path)))
        return
    for child in element:
        if isinstance(child.tag, str):
            _walk(child, here, sites, values)


def apply_startup_values(xml: str, values: StartupValues) -> Tuple[str, List[_Site]]:
    """The definition with this setup's startup values, and the registered constraint sites."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(xml, parser=parser)
    sites: List[_Site] = []
    _walk(root, [], sites, values)
    ET.register_namespace("", NS)
    ET.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")
    return ET.tostring(root, encoding="unicode"), sites


def _navigate(feature, path: List[tuple]):
    """The parsed Constrained type at an XML path (see _walk)."""
    node = feature
    for i, step in enumerate(path):
        kind, last = step[0], i == len(path) - 1
        if kind == "Command":
            node = feature.commands[step[1]]
        elif kind == "Property":
            node = feature.properties[step[1]].data_type
        elif kind == "DataTypeDefinition":
            node = feature.data_type_definitions[step[1]].data_type
        elif kind in ("Parameter", "Response", "IntermediateResponse"):
            table = {"Parameter": node.parameters, "Response": node.responses,
                     "IntermediateResponse": getattr(node, "intermediate_responses", {})}[kind]
            node = table[step[1]].data_type
        elif kind == "Element":
            node = node.elements[step[1]].data_type
        elif kind == "List":
            node = node.data_type
        elif kind == "Constrained" and not last:
            node = node.data_type
    return node


class ConstraintRegistry:
    """Every parsed copy of a setup-dependent bound, by kind (travel.X, span.Y, ...)."""

    def __init__(self):
        self.entries: Dict[str, list] = {}

    def add(self, kind: str, constrained) -> None:
        self.entries.setdefault(kind, []).append(constrained)

    def set_bounds(self, kind: str, minimum: float, maximum: float) -> int:
        for constrained in self.entries.get(kind, []):
            set_bounds(constrained, minimum, maximum)
        return len(self.entries.get(kind, []))


def set_bounds(constrained, minimum: float, maximum: float) -> None:
    """Replace (never append) the inclusive bounds of a parsed Constrained type, keeping its
    other constraints. Idempotent; internal: Constrained.constraints of unitelabs-sila 0.14."""
    from sila.framework.constraints import MaximalInclusive, MinimalInclusive
    from sila.framework.data_types import Real
    keep = [c for c in constrained.constraints
            if not isinstance(c, (MinimalInclusive, MaximalInclusive))]
    constrained.constraints = [MinimalInclusive(Real(float(minimum))),
                               MaximalInclusive(Real(float(maximum)))] + keep


def _factories() -> dict:
    from sila import server
    return {"unobservable_command_factory": server.UnobservableCommand,
            "observable_command_factory": server.ObservableCommand,
            "unobservable_property_factory": server.UnobservableProperty,
            "observable_property_factory": server.ObservableProperty,
            "metadata_factory": server.Metadata}


def load_feature(identifier: str, values: StartupValues,
                 registry: Optional[ConstraintRegistry] = None,
                 execution_lifetime_s: Optional[float] = None):
    """Parse one feature definition with server handlers; observable commands get the
    execution lifetime (M7: results stay readable that long)."""
    from sila.framework.common.feature import Feature
    with open(fdl_path(identifier), encoding="utf-8") as f:
        xml = f.read()
    sites = []
    if identifier not in STANDARD:
        xml, sites = apply_startup_values(xml, values)
    feature = Feature.from_definition(xml, _factories())
    if registry is not None:
        for site in sites:
            registry.add(site.kind, _navigate(feature, site.path))
    if execution_lifetime_s:
        lifetime = datetime.timedelta(seconds=execution_lifetime_s)
        for command in feature.commands.values():
            if hasattr(command, "lifetime"):
                command.lifetime = lifetime
    return feature
