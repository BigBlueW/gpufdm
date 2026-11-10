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

DTYPE = torch.float64


def _numbers(text):
    return [float(x) for x in text.split()]


class Table:
    """1D (row), 2D (row × column) or 3D (row × column × table) lookup, batched over the keys."""

    def __init__(self, el, device=None):
        self.name = el.get("name")
        self.vars = {}
        for iv in el.findall("independentVar"):
            self.vars[iv.get("lookup", "row")] = iv.text.strip()
        datas = el.findall("tableData")
        dev = device
        if "table" in self.vars:                              # 3D: one 2D table per breakpoint
            self.kind = 3
            self.breaks = torch.tensor([float(d.get("breakPoint")) for d in datas], dtype=DTYPE, device=dev)
            self.sub = [self._parse2d(d.text, dev) for d in datas]
        elif "column" in self.vars:
            self.kind = 2
            self.rows, self.cols, self.data = self._parse2d(datas[0].text, dev)
        else:
            self.kind = 1
            v = torch.tensor(_numbers(datas[0].text), dtype=DTYPE, device=dev).reshape(-1, 2)
            self.x, self.y = v[:, 0].contiguous(), v[:, 1].contiguous()

    @staticmethod
    def _parse2d(text, dev):
        lines = [l.split() for l in text.strip().splitlines() if l.strip()]
        cols = torch.tensor([float(x) for x in lines[0]], dtype=DTYPE, device=dev)
        rows = torch.tensor([float(l[0]) for l in lines[1:]], dtype=DTYPE, device=dev)
        data = torch.tensor([[float(x) for x in l[1:]] for l in lines[1:]], dtype=DTYPE, device=dev)
        return rows, cols, data

    def to(self, device):
        for k, v in list(self.__dict__.items()):
            if torch.is_tensor(v):
                setattr(self, k, v.to(device))
        if self.kind == 3:
            self.breaks = self.breaks.to(device)
            self.sub = [tuple(t.to(device) for t in s) for s in self.sub]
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
        rk = get(self.vars["row"])
        if self.kind == 1:
            return self._eval1(self.x, self.y, rk)
        ck = get(self.vars["column"])
        if self.kind == 2:
            return self._eval2(self.rows, self.cols, self.data, rk, ck)
        tk = get(self.vars["table"])
        vals = torch.stack([self._eval2(*s, rk, ck) for s in self.sub])      # [T, N]
        t, tf = self._seg(self.breaks, tk)
        idx = torch.arange(tk.shape[0], device=tk.device)
        y0 = vals[t - 1, idx]
        out = tf * (vals[t, idx] - y0) + y0
        # FGTable 3D: outer key at or beyond an end breakpoint → that table's value (FGTable.cpp:576-579)
        return torch.where(tk <= self.breaks[0], vals[0], torch.where(tk >= self.breaks[-1], vals[-1], out))


_UNARY = {
    "sin": torch.sin, "cos": torch.cos, "tan": torch.tan, "asin": torch.asin, "acos": torch.acos,
    "atan": torch.atan, "abs": torch.abs, "exp": torch.exp, "ln": torch.log, "log2": torch.log2,
    "log10": torch.log10, "sqrt": torch.sqrt, "floor": torch.floor, "ceil": torch.ceil, "sign": torch.sign,
    "toradians": lambda x: x * (math.pi / 180.0), "todegrees": lambda x: x * (180.0 / math.pi),
    "integer": torch.trunc,
}
_CMP = {"lt": torch.lt, "le": torch.le, "gt": torch.gt, "ge": torch.ge, "eq": torch.eq, "nq": torch.ne}


def compile_node(el, device=None):
    """One element of a function body → callable(get)."""
    tag = el.tag
    if tag == "property":
        name = el.text.strip()
        if name.startswith("-"):
            name = name[1:]
            return lambda get: -get(name)
        return lambda get: get(name)
    if tag == "value":
        v = float(el.text)
        return lambda get: torch.as_tensor(v, dtype=DTYPE)
    if tag == "table":
        t = Table(el, device)
        return t
    kids = [compile_node(k, device) for k in el if k.tag != "description"]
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
        return lambda get: kids[0](get) / kids[1](get)
    if tag == "pow":
        return lambda get: torch.pow(kids[0](get), kids[1](get))
    if tag == "atan2":
        return lambda get: torch.atan2(kids[0](get), kids[1](get))
    if tag == "min":
        def f(get):
            out = kids[0](get)
            for k in kids[1:]:
                out = torch.minimum(torch.as_tensor(out), torch.as_tensor(k(get)))
            return out
        return f
    if tag == "max":
        def f(get):
            out = kids[0](get)
            for k in kids[1:]:
                out = torch.maximum(torch.as_tensor(out), torch.as_tensor(k(get)))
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
            ii = i.to(torch.long)
            valid = (ii >= 0) & (ii < len(kids) - 1)
            pick = opts.gather(0, ii.clamp(0, len(kids) - 2).unsqueeze(0)).squeeze(0)
            return torch.where(valid, pick, torch.zeros_like(pick))
        return f
    if tag == "fraction":
        return lambda get: torch.frac(kids[0](get))
    if tag == "mod":
        return lambda get: torch.fmod(kids[0](get), kids[1](get))
    raise NotImplementedError(f"JSBSim function element <{tag}> is not supported yet")


class Function:
    """A named <function>: its body is exactly one element."""

    def __init__(self, el, device=None):
        self.name = el.get("name")
        body = [k for k in el if k.tag != "description"]
        assert len(body) == 1, (self.name, [k.tag for k in body])
        self.node = compile_node(body[0], device)

    def __call__(self, get):
        return self.node(get)


def load_xml(path):
    return ET.parse(path).getroot()
