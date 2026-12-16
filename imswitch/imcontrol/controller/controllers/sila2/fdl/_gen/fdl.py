"""Tiny FDL writer: Python description -> SiLA 2 Feature Definition XML."""
from xml.sax.saxutils import escape

# ---------------------------------------------------------------- units
def U(label, factor, comps, offset=0):
    return ("Unit", label, factor, offset, comps)

UM = U("µm", "0.000001", [("Meter", 1)])
NM = U("nm", "0.000000001", [("Meter", 1)])
MS = U("ms", "0.001", [("Second", 1)])
S = U("s", "1", [("Second", 1)])
PCT = U("%", "0.01", [("Dimensionless", 1)])
DEG = U("°", "0.017453292519943295", [("Dimensionless", 1)])
UM_PER_S = U("µm/s", "0.000001", [("Meter", 1), ("Second", -1)])
MW = U("mW", "0.001", [("Kilogram", 1), ("Meter", 2), ("Second", -3)])

# ---------------------------------------------------------------- types
def B(t):
    return ("Basic", t)

def R(name):
    return ("Ref", name)

def L(dt):
    return ("List", dt)

def C(dt, **cons):
    return ("Con", dt, cons)

def ST(*elements):
    return ("Struct", list(elements))

def E(ident, display, desc, dt):
    return (ident, display, desc, dt)

def Opt(dt):
    """SiLA has no optional type: a list with at most one element is the idiom."""
    return C(L(dt), MaximalElementCount=1)

import re as _re


def wire(name):
    """CDK 0.18 enum wire value: member NAME_IN_UPPER_SNAKE -> 'name in upper snake' (data_types/enum.py
    _name_to_value). The generator takes the PascalCase spelling, derives the Python member name, then the
    wire value, so the XML shows what an enum.Enum server emits."""
    n = name.replace("SiLA", "Sila")
    n = _re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", n)
    return n.lower().replace("_", " ")


def member(name):
    """Python enum member name for a PascalCase spelling (for DECISIONS.md and IMPLEMENTATION.md)."""
    return wire(name).upper().replace(" ", "_")


def Enum(values):
    """A state or category: enum.Enum on the server, Set of CDK wire values in the XML."""
    return C(B("String"), Set=[wire(v) for v in values])


def Literal(values):
    """A Set of exact strings (axis names, unit labels, SiLA type names): typing.Literal on the server."""
    return C(B("String"), Set=list(values))

def Real(unit=None, **cons):
    if unit:
        cons["Unit"] = unit
    return C(B("Real"), **cons) if cons else B("Real")

def Int(**cons):
    return C(B("Integer"), **cons) if cons else B("Integer")

def Bin(maintype, subtype):
    return C(B("Binary"), ContentType=(maintype, subtype))

# ---------------------------------------------------------------- rendering
def _ind(n):
    return "  " * n

def _dt(dt, n):
    kind = dt[0]
    o = []
    if kind == "Basic":
        o.append(f"{_ind(n)}<Basic>{dt[1]}</Basic>")
    elif kind == "Ref":
        o.append(f"{_ind(n)}<DataTypeIdentifier>{dt[1]}</DataTypeIdentifier>")
    elif kind == "List":
        o.append(f"{_ind(n)}<List>")
        o.append(f"{_ind(n+1)}<DataType>")
        o += _dt(dt[1], n + 2)
        o.append(f"{_ind(n+1)}</DataType>")
        o.append(f"{_ind(n)}</List>")
    elif kind == "Struct":
        o.append(f"{_ind(n)}<Structure>")
        for el in dt[1]:
            o += _element("Element", el, n + 1)
        o.append(f"{_ind(n)}</Structure>")
    elif kind == "Con":
        o.append(f"{_ind(n)}<Constrained>")
        o.append(f"{_ind(n+1)}<DataType>")
        o += _dt(dt[1], n + 2)
        o.append(f"{_ind(n+1)}</DataType>")
        o.append(f"{_ind(n+1)}<Constraints>")
        o += _cons(dt[2], n + 2)
        o.append(f"{_ind(n+1)}</Constraints>")
        o.append(f"{_ind(n)}</Constrained>")
    else:
        raise ValueError(kind)
    return o

def _cons(c, n):
    o = []
    for k, v in c.items():
        if k == "Set":
            o.append(f"{_ind(n)}<Set>")
            for val in v:
                o.append(f"{_ind(n+1)}<Value>{escape(str(val))}</Value>")
            o.append(f"{_ind(n)}</Set>")
        elif k == "Unit":
            _, label, factor, offset, comps = v
            o.append(f"{_ind(n)}<Unit>")
            o.append(f"{_ind(n+1)}<Label>{escape(label)}</Label>")
            o.append(f"{_ind(n+1)}<Factor>{factor}</Factor>")
            o.append(f"{_ind(n+1)}<Offset>{offset}</Offset>")
            for si, ex in comps:
                o.append(f"{_ind(n+1)}<UnitComponent>")
                o.append(f"{_ind(n+2)}<SIUnit>{si}</SIUnit>")
                o.append(f"{_ind(n+2)}<Exponent>{ex}</Exponent>")
                o.append(f"{_ind(n+1)}</UnitComponent>")
            o.append(f"{_ind(n)}</Unit>")
        elif k == "ContentType":
            o.append(f"{_ind(n)}<ContentType>")
            o.append(f"{_ind(n+1)}<Type>{v[0]}</Type>")
            o.append(f"{_ind(n+1)}<Subtype>{v[1]}</Subtype>")
            o.append(f"{_ind(n)}</ContentType>")
        elif k == "Schema":
            o.append(f"{_ind(n)}<Schema>")
            o.append(f"{_ind(n+1)}<Type>{v[0]}</Type>")
            o.append(f"{_ind(n+1)}<{v[1]}>{escape(v[2])}</{v[1]}>")
            o.append(f"{_ind(n)}</Schema>")
        elif k == "AllowedTypes":
            o.append(f"{_ind(n)}<AllowedTypes>")
            for t in v:
                o.append(f"{_ind(n+1)}<DataType>")
                o += _dt(t, n + 2)
                o.append(f"{_ind(n+1)}</DataType>")
            o.append(f"{_ind(n)}</AllowedTypes>")
        elif k == "_dyn":
            o.append(f"{_ind(n)}<!-- startup value: {escape(v)} -->")
        else:
            o.append(f"{_ind(n)}<{k}>{escape(str(v))}</{k}>")
    return o

def _desc(text, n):
    text = " ".join(text.split()) if "\n\n" not in text else "\n".join(
        _ind(n + 1) + " ".join(p.split()) for p in text.strip().split("\n\n"))
    if "\n" in text:
        return [f"{_ind(n)}<Description>", escape(text).replace("\n", "\n\n"), f"{_ind(n)}</Description>"]
    return [f"{_ind(n)}<Description>{escape(text)}</Description>"]

def _element(tag, el, n):
    ident, display, desc, dt = el
    o = [f"{_ind(n)}<{tag}>", f"{_ind(n+1)}<Identifier>{ident}</Identifier>",
         f"{_ind(n+1)}<DisplayName>{escape(display)}</DisplayName>"]
    o += _desc(desc, n + 1)
    o.append(f"{_ind(n+1)}<DataType>")
    o += _dt(dt, n + 2)
    o.append(f"{_ind(n+1)}</DataType>")
    o.append(f"{_ind(n)}</{tag}>")
    return o

def _errors(errs, n):
    if not errs:
        return []
    o = [f"{_ind(n)}<DefinedExecutionErrors>"]
    o += [f"{_ind(n+1)}<Identifier>{e[1] if isinstance(e, tuple) else e}</Identifier>" for e in errs]
    o.append(f"{_ind(n)}</DefinedExecutionErrors>")
    return o

def Cmd(ident, display, desc, observable, params=(), responses=(), intermediates=(), errors=()):
    return ("Command", ident, display, desc, observable, params, responses, intermediates, errors)

def Prop(ident, display, desc, observable, dt, errors=()):
    return ("Property", ident, display, desc, observable, dt, errors)

def TypeDef(ident, display, desc, dt):
    return ("TypeDef", ident, display, desc, dt)

def Err(ident, display, desc):
    return ("Error", ident, display, desc)

def feature(ident, display, desc, items, originator="com.openuc2", category="microscopy",
            version="1.0", maturity="Draft"):
    o = ['<?xml version="1.0" encoding="utf-8" ?>',
         f'<Feature SiLA2Version="1.1" FeatureVersion="{version}" MaturityLevel="{maturity}" '
         f'Originator="{originator}" Category="{category}"',
         '         xmlns="http://www.sila-standard.org"',
         '         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"',
         '         xsi:schemaLocation="http://www.sila-standard.org '
         'https://gitlab.com/SiLA2/sila_base/raw/master/schema/FeatureDefinition.xsd">',
         f"  <Identifier>{ident}</Identifier>",
         f"  <DisplayName>{escape(display)}</DisplayName>"]
    o += _desc(desc, 1)
    order = {"Command": 0, "Property": 1, "TypeDef": 2, "Error": 3}
    for it in sorted(items, key=lambda i: order[i[0]]):
        if it[0] == "Command":
            _, cid, disp, d, obs, params, resps, inters, errs = it
            o += [f"  <Command>", f"    <Identifier>{cid}</Identifier>",
                  f"    <DisplayName>{escape(disp)}</DisplayName>"]
            o += _desc(d, 2)
            o.append(f"    <Observable>{'Yes' if obs else 'No'}</Observable>")
            for p in params:
                o += _element("Parameter", p, 2)
            for r in resps:
                o += _element("Response", r, 2)
            for r in inters:
                o += _element("IntermediateResponse", r, 2)
            o += _errors(errs, 2)
            o.append("  </Command>")
        elif it[0] == "Property":
            _, pid, disp, d, obs, dt, errs = it
            o += ["  <Property>", f"    <Identifier>{pid}</Identifier>",
                  f"    <DisplayName>{escape(disp)}</DisplayName>"]
            o += _desc(d, 2)
            o.append(f"    <Observable>{'Yes' if obs else 'No'}</Observable>")
            o.append("    <DataType>")
            o += _dt(dt, 3)
            o.append("    </DataType>")
            o += _errors(errs, 2)
            o.append("  </Property>")
        elif it[0] == "TypeDef":
            _, tid, disp, d, dt = it
            o += _element("DataTypeDefinition", (tid, disp, d, dt), 1)
        elif it[0] == "Error":
            _, eid, disp, d = it
            o += ["  <DefinedExecutionError>", f"    <Identifier>{eid}</Identifier>",
                  f"    <DisplayName>{escape(disp)}</DisplayName>"]
            o += _desc(d, 2)
            o.append("  </DefinedExecutionError>")
    o.append("</Feature>")
    return "\n".join(o) + "\n"
