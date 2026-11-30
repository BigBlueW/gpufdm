"""JSBSim XML <function> / <table> → batched torch.

A compiled node is a callable `node(get) -> Tensor[N]`, where `get(name)` returns the batched value of a JSBSim
property (the caller decides whether that is a golden value, another compiled function, or live state).

Semantics follow JSBSim 1.3.1 (src/math/FGTable.cpp, FGFunction.cpp):
- tables never extrapolate: keys are clamped to the first / last breakpoint;
- 1D and ND tables interpolate as Factor*(y1 - y0) + y0; 2D tables blend rows first
  (rF*D[r] + (1-rF)*D[r-1]) and then columns, in that order, so rounding matches.
"""
import math
import xml.etree.ElementTree as ET

import torch

from gpufdm.props import canon

DTYPE = torch.float64


def _numbers(text):
    return [float(x) for x in text.split()]


_AXES = {"": 0, "row": 0, "axis1": 0, "column": 1, "axis2": 1, "table": 2, "axis3": 2}


def _axis(lookup):
    """FGTable ParseLookupAxis: row/axis1, column/axis2, table/axis3, axisN."""
    if lookup in _AXES:
        return _AXES[lookup]
    assert lookup.startswith("axis") and lookup[4:].isdigit() and int(lookup[4:]) >= 1, \
        f"FGTable: lookup axis specification not understood: {lookup}"
    return int(lookup[4:]) - 1


def _leaf(text, dev, dims=None):
    """A numeric <tableData>: 1D (x y pairs) or 2D (header line of column keys, then key + values per row).
    FGTable InferLeafDimension: one line of two numbers or every line two numbers is 1D, a second line one number longer
    than the first is 2D."""
    lines = [l.split() for l in text.strip().splitlines() if l.strip()]
    if dims is None:
        dims = 2 if len(lines) > 1 and len(lines[1]) == len(lines[0]) + 1 else 1
    if dims == 1:
        v = torch.tensor([float(x) for l in lines for x in l], dtype=DTYPE, device=dev).reshape(-1, 2)
        return ("1", v[:, 0].contiguous(), v[:, 1].contiguous())
    cols = torch.tensor([float(x) for x in lines[0]], dtype=DTYPE, device=dev)
    rows = torch.tensor([float(l[0]) for l in lines[1:]], dtype=DTYPE, device=dev)
    data = torch.tensor([[float(x) for x in l[1:]] for l in lines[1:]], dtype=DTYPE, device=dev)
    return ("2", rows, cols, data)


def _node(el, dev, top_dims=None):
    """FGTable's nesting: a <table> with one <tableData> child is a 1D / 2D table; several <tableData> children
    (each with a breakPoint) are the slices of an N-D table along the next axis, each slice a table of one dimension
    less (a numeric leaf, or a <tableData> that itself holds <tableData> slices). Returns (node, dimension count)."""
    kids = el.findall("tableData")
    if el.tag == "tableData" and not kids:
        node = _leaf(el.text, dev)
    elif el.tag != "tableData" and len(kids) == 1:
        node = _leaf(kids[0].text, dev, top_dims)
    elif len(kids) > 1:
        subs = [_node(k, dev) for k in kids]
        dims = {d for _, d in subs}
        assert len(dims) == 1, "FGTable: inconsistent sub-table dimensionality in nested table"
        d = dims.pop() + 1
        assert d >= 3, "FGTable: nested tables must contain at least 2D subtables"
        assert all(k.get("breakPoint") is not None for k in kids), "FGTable: missing breakPoint on <tableData>"
        breaks = [float(k.get("breakPoint")) for k in kids]
        assert all(breaks[i] > breaks[i - 1] for i in range(1, len(breaks))), \
            "FGTable: breakpoint lookup is not monotonically increasing"
        return ("n", torch.tensor(breaks, dtype=DTYPE, device=dev), [n for n, _ in subs]), d
    else:
        raise AssertionError("FGTable: <tableData> elements are missing")
    return node, (2 if node[0] == "2" else 1)


def _to(node, dev):
    if node[0] == "n":
        return ("n", node[1].to(dev), [_to(n, dev) for n in node[2]])
    return (node[0],) + tuple(t.to(dev) for t in node[1:])


class Table:
    """1D (row), 2D (row × column) or N-D lookup (a <tableData breakPoint> slice per value of the next axis, nested
    for 4D and up), batched over the keys."""

    def __init__(self, el, device=None, prefix=None):
        # FGTable::bind: a named table (not internal) is a property whose value is the lookup (tied getter)
        nm = el.get("name")
        self.name = None if not nm or el.get("type") == "internal" else _table_prop(nm, prefix)
        self.last = None
        axes = {_axis(iv.get("lookup", "row")): _hash(canon(iv.text), prefix) for iv in el.findall("independentVar")}
        dims = None
        if axes:
            n = max(axes) + 1
            assert all(i in axes for i in range(n)), "FGTable: missing lookup axis"
            dims = n
        self.node, nd = _node(el, device, dims)
        assert dims is None or dims == nd, \
            f"FGTable: {dims} lookup axes were declared, but the tableData nesting implies a {nd}D table."
        self.nd = nd
        self.axes = [axes[i] for i in range(nd)]

    def to(self, device):
        self.node = _to(self.node, device)
        return self

    @staticmethod
    def _seg(xs, key):
        """Segment index i (1..n-1) and factor in [0, 1], JSBSim style: clamp, then linear."""
        n = xs.shape[0]
        k = torch.clamp(key, xs[0], xs[-1])
        i = torch.searchsorted(xs, k.contiguous(), right=False).clamp(1, n - 1)
        x0 = xs[i - 1]
        f = ((k - x0) / (xs[i] - x0)).clamp(0.0, 1.0)
        return i, f

    @staticmethod
    def _eval1(xs, ys, key):
        # FGTable::GetValue(key): at or beyond an end breakpoint it returns that end value itself, not f*(y1-y0)+y0
        i, f = Table._seg(xs, key)
        y0 = ys[i - 1]
        out = f * (ys[i] - y0) + y0
        return torch.where(key <= xs[0], ys[0], torch.where(key >= xs[-1], ys[-1], out))

    @staticmethod
    def _eval2(rows, cols, data, rkey, ckey):
        if cols.shape[0] == 1:
            return Table._eval1(rows, data[:, 0], rkey)
        c, cf = Table._seg(cols, ckey)
        if rows.shape[0] == 1:
            y0 = data[0, c - 1]
            return cf * (data[0, c] - y0) + y0
        r, rf = Table._seg(rows, rkey)
        col1 = rf * data[r, c - 1] + (1.0 - rf) * data[r - 1, c - 1]
        col2 = rf * data[r, c] + (1.0 - rf) * data[r - 1, c]
        return cf * (col2 - col1) + col1

    def __call__(self, get):
        out = self._lookup(get)
        self.last = out
        return out

    def _lookup(self, get):
        keys = [get(v) for v in self.axes]
        if getattr(self, "_dev", None) != keys[0].device:      # built on the CPU by a module that was given no device
            self.to(keys[0].device)                            # (the eager reset runs before any CUDA-graph capture)
            self._dev = keys[0].device
        return self._eval(self.node, keys)

    @staticmethod
    def _eval(node, keys):
        if node[0] == "1":
            return Table._eval1(node[1], node[2], keys[0])
        if node[0] == "2":
            return Table._eval2(node[1], node[2], node[3], keys[0], keys[1])
        breaks, subs = node[1], node[2]
        outer = keys[Table._dims(node) - 1]
        vals = torch.stack([Table._eval(n, keys) for n in subs])      # [T, N]
        t, tf = Table._seg(breaks, outer)
        idx = torch.arange(outer.shape[0], device=outer.device)
        y0 = vals[t - 1, idx]
        out = tf * (vals[t, idx] - y0) + y0
        # FGTable ND: outer key at or beyond an end breakpoint → that slice's value (FGTable.cpp, GetValue(const double*))
        return torch.where(outer <= breaks[0], vals[0], torch.where(outer >= breaks[-1], vals[-1], out))

    @staticmethod
    def _dims(node):
        return {"1": 1, "2": 2}[node[0]] if node[0] != "n" else Table._dims(node[2][0]) + 1


_HUGE = float("inf")                                          # HUGE_VAL


def _guard(cond, f, x, fallback):
    return torch.where(cond, f(torch.where(cond, x, torch.ones_like(x))), torch.full_like(x, fallback))


_INVLOG2 = 1.0 / math.log10(2.0)
# FGFunction.cpp (1.3.1): the exact expression each operation evaluates, including its guards
_UNARY = {
    "sin": torch.sin, "cos": torch.cos, "tan": torch.tan, "asin": torch.asin, "acos": torch.acos,
    "atan": torch.atan, "abs": torch.abs, "exp": torch.exp, "floor": torch.floor, "ceil": torch.ceil,
    "ln": lambda x: _guard(x > 0.0, torch.log, x, -_HUGE),
    "log10": lambda x: _guard(x > 0.0, torch.log10, x, -_HUGE),
    "log2": lambda x: _guard(x > 0.0, lambda y: torch.log10(y) * _INVLOG2, x, -_HUGE),
    "sqrt": lambda x: _guard(x >= 0.0, torch.sqrt, x, -_HUGE),
    "sign": lambda x: torch.where(x < 0.0, -1.0, 1.0).to(DTYPE),              # 0 counts as positive
    "toradians": lambda x: x * math.pi / 180.0, "todegrees": lambda x: x * 180.0 / math.pi,
    "integer": torch.trunc, "fraction": lambda x: _modf_frac(x),
}


def _modf_frac(x):
    """modf's fractional part: the sign of x (also -0.0 for negative integers), ±0 for ±inf."""
    f = torch.where(torch.isinf(x), torch.zeros_like(x), x - torch.trunc(x))
    return torch.copysign(f, x)
_CMP = {"lt": torch.lt, "le": torch.le, "gt": torch.gt, "ge": torch.ge, "eq": torch.eq, "nq": torch.ne}


_TABLES = []                                                  # tables created while compiling one Function
_ALIAS = {"p": "property", "v": "value", "t": "table"}         # FGFunction accepts both spellings
# every element compile_node handles (tools/coverage.py compares aircraft files against this)
SUPPORTED = {"property", "value", "table", "pi", "product", "sum", "difference", "quotient", "pow", "atan2", "min",
             "max", "avg", "and", "or", "not", "ifthen", "switch", "mod", "fmod", "roundmultiple",
             "interpolate1d"} | set(_ALIAS) | set(_UNARY) | set(_CMP)


def _t(x):
    return torch.as_tensor(x, dtype=DTYPE)


def _same_device(a, b):
    """A constant operand is a 0-dim CPU tensor; next to a CUDA tensor, torch.where / division with it would copy it
    to the device (not allowed while a CUDA graph is captured): expand it there without a host-to-device copy."""
    if a.device != b.device:
        if b.dim() == 0 and b.device.type == "cpu":
            b = torch.full_like(a, float(b))
        elif a.dim() == 0 and a.device.type == "cpu":
            a = torch.full_like(b, float(a))
    return a, b


def _round(x):
    """C round(): halves away from zero (torch.round rounds half to even)."""
    r = torch.trunc(x)
    out = r + torch.where((x - r).abs() >= 0.5, torch.where(x < 0.0, -1.0, 1.0).to(DTYPE), torch.zeros_like(x))
    return torch.copysign(out, x)                     # round(-0.4) == -0.0


def _interp1d(kids):
    """<interpolate1d> x, x0, y0, x1, y1, ...: clamped piecewise linear, ymin + (x-xmin)*(ymax-ymin)/(xmax-xmin)."""
    def f(get):
        x = _t(kids[0](get))
        xs = [_t(k(get)) for k in kids[1::2]]
        ys = [_t(k(get)) for k in kids[2::2]]
        out = torch.zeros_like(x / 1.0)
        done = torch.zeros_like(out, dtype=torch.bool)
        for j in range(len(xs) - 1):
            x0, y0, x1, y1 = xs[j], ys[j], xs[j + 1], ys[j + 1]
            seg = ~done & (x < x1)
            out = torch.where(seg, y0 + (x - x0) * (y1 - y0) / (x1 - x0), out)
            done = done | seg
        out = torch.where(x <= xs[0], ys[0].expand_as(out), out)
        out = torch.where(~done & (x >= xs[-1]), ys[-1].expand_as(out), out)
        return torch.where(x == xs[-1], ys[-1].expand_as(out), out)
    return f


def _table_prop(name, prefix):
    from gpufdm.props import mk_property_name
    if prefix is not None:
        name = name.replace("#", str(prefix)) if "#" in name else f"{prefix}/{name}"
    return canon(mk_property_name(name, False))


def _hash(name, prefix):
    """'#' in a property name is replaced by the owner's number (engine, tank ...; FGFunction Prefix)."""
    if "#" in name:
        if prefix is None:
            raise ValueError(f"'#' in {name} outside an indexed element")
        name = name.replace("#", str(prefix))
    return canon(name)


def compile_node(el, device=None, prefix=None):
    """One element of a function body → callable(get). prefix: the number '#' stands for."""
    tag = _ALIAS.get(el.tag, el.tag)
    if tag == "pi":
        return lambda get: torch.as_tensor(math.pi, dtype=DTYPE)
    if tag == "property":
        assert el.get("apply") is None, "<property apply=...> (template functions) not supported"
        name = el.text.strip()
        if name.startswith("-"):
            name = _hash(name[1:], prefix)
            return lambda get: -get(name)
        name = _hash(name, prefix)
        return lambda get: get(name)
    if tag == "value":
        v = float(el.text)
        return lambda get: torch.as_tensor(v, dtype=DTYPE)
    if tag == "table":
        t = Table(el, device, prefix)
        _TABLES.append(t)
        return t
    kids = [compile_node(k, device, prefix) for k in el if k.tag != "description"]
    if tag == "product":
        def f(get):
            out = kids[0](get)
            for k in kids[1:]:
                out = out * k(get)
            return out
        return f
    if tag == "sum":
        def f(get):
            out = kids[0](get)
            for k in kids[1:]:
                out = out + k(get)
            return out
        return f
    if tag == "difference":
        def f(get):
            out = kids[0](get)
            for k in kids[1:]:
                out = out - k(get)
            return out
        return f
    if tag == "quotient":
        def f(get):
            a, b = _t(kids[0](get)), _t(kids[1](get))
            a, b = _same_device(a, b)
            return torch.where(b != 0.0, a / torch.where(b != 0.0, b, torch.ones_like(b)), torch.full_like(a / 1.0, _HUGE))
        return f
    if tag == "fmod":
        def f(get):
            a, b = _t(kids[0](get)), _t(kids[1](get))
            a, b = _same_device(a, b)
            return torch.where(b != 0.0, torch.fmod(a, torch.where(b != 0.0, b, torch.ones_like(b))), torch.full_like(a / 1.0, _HUGE))
        return f
    if tag == "roundmultiple":
        if len(kids) == 1:
            return lambda get: _round(_t(kids[0](get)))
        return lambda get: _round(_t(kids[0](get)) / _t(kids[1](get))) * _t(kids[1](get))
    if tag == "interpolate1d":
        return _interp1d(kids)
    if tag == "pow":
        return lambda get: torch.pow(kids[0](get), kids[1](get))
    if tag == "atan2":
        return lambda get: torch.atan2(kids[0](get), kids[1](get))
    if tag in ("min", "max"):
        # start at ±HUGE_VAL and replace only on a strict < / >: the first of equal values (0.0 vs -0.0) wins
        # and a NaN argument is skipped
        lt = tag == "min"

        def f(get):
            out = None
            for k in kids:
                x = _t(k(get))
                if out is None:
                    out = torch.full_like(x / 1.0, _HUGE if lt else -_HUGE)
                x, out = _same_device(x, out)
                out = torch.where((x < out) if lt else (x > out), x, out)
            return out
        return f
    if tag == "avg":
        def f(get):
            out = kids[0](get)
            for k in kids[1:]:
                out = out + k(get)
            return out / len(kids)
        return f
    if tag in _UNARY:
        op = _UNARY[tag]
        return lambda get: op(kids[0](get))
    if tag in _CMP:
        op = _CMP[tag]
        return lambda get: op(kids[0](get), kids[1](get)).to(DTYPE)
    if tag == "and":
        def f(get):
            out = kids[0](get) != 0
            for k in kids[1:]:
                out = out & (k(get) != 0)
            return out.to(DTYPE)
        return f
    if tag == "or":
        def f(get):
            out = kids[0](get) != 0
            for k in kids[1:]:
                out = out | (k(get) != 0)
            return out.to(DTYPE)
        return f
    if tag == "not":
        return lambda get: (kids[0](get) == 0).to(DTYPE)
    if tag == "ifthen":
        return lambda get: torch.where(kids[0](get) != 0, kids[1](get), kids[2](get))
    if tag == "switch":
        # <switch> index, option0, option1, ... ; JSBSim truncates the index and clamps nothing (out of range → 0.0? see FGFunction)
        def f(get):
            i = kids[0](get)
            opts = torch.stack([torch.as_tensor(k(get), dtype=DTYPE).expand_as(i) for k in kids[1:]])
            ii = (i + 0.5).to(torch.long)          # size_t(temp + 0.5)
            valid = (ii >= 0) & (ii < len(kids) - 1)
            pick = opts.gather(0, ii.clamp(0, len(kids) - 2).unsqueeze(0)).squeeze(0)
            return torch.where(valid, pick, torch.zeros_like(pick))
        return f
    if tag == "mod":       # static_cast<int>(a) % static_cast<int>(b)
        return lambda get: torch.fmod(torch.trunc(_t(kids[0](get))), torch.trunc(_t(kids[1](get)))) + 0.0  # int: no -0
    raise NotImplementedError(f"JSBSim function element <{tag}> is not supported yet")


class Function:
    """A named <function>: its body is exactly one element."""

    def __init__(self, el, device=None, prefix=None):
        self.name = None if el.get("name") is None else _hash(el.get("name"), prefix)
        body = [k for k in el if k.tag != "description"]
        assert len(body) == 1, (self.name, [k.tag for k in body])
        _TABLES.clear()
        self.node = compile_node(body[0], device, prefix)
        self.tables = [t for t in _TABLES if t.name]          # named tables inside: properties of their own
        _TABLES.clear()

    def write_tables(self, P):
        for t in self.tables:
            if t.last is not None:
                P[t.name] = t.last

    def __call__(self, get):
        return self.node(get)


def load_xml(path):
    return ET.parse(path).getroot()
