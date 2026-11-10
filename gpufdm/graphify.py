"""Capture a Python function that updates module state as one CUDA graph, without rewriting the modules.

    sg = StateGraph(roots=[obj1, obj2, ...], fn=callable, generators=[gen])
    sg.run()        # first call: warm-up, capture, replay; later calls: replay
    ...             # anything done to the state outside the graph (masked resets) that REASSIGNS tensors:
    sg.rebind()     # copy them into the captured buffers (shapes must not change)

The modules keep their state as tensor attributes, in dicts (P) and lists, and routinely replace them
(x = torch.where(...)). A graph replays fixed addresses, so:
  - every tensor reachable from the roots (attributes of non-torch objects, dict values, list items, recursively)
    is a reference and gets its own buffer at capture (shared tensors are split: each reference its copy);
  - the captured function ends by copying every reference that now points to a new tensor into its buffer
    (snapshotting first those new values that are themselves buffers: propagate rotates its AB3 history);
  - rebind() does the same thing eagerly, after out-of-graph code.
Warm-up (needed before capture) runs the function twice on a side stream; all state is saved before and restored
after it, generator states included, so the first run() leaves exactly the state one eager call would.
Tensors a function call creates that did not exist before (new dict keys) are kept as buffers from warm-up on.
An object may name attributes in _graph_static: tensors there (and in dicts / lists under them) are read-only for the
captured function — never reassigned or written by it, only written in place between calls — so they are not saved,
copied or rebound: the graph reads them where they are. For big read-only banks (policy weight slots), whose copy
would otherwise double their memory at capture.
"""
import torch

_FOREIGN = {"torch", "numpy", "builtins", "types", "functools", "collections"}
_SKIP_ATTRS = {"_scratch", "_sg", "_pool"}   # reset.FDM.s helper for masked resets (other shapes, not stepped); the
                                              # StateGraph itself when stored on a root; the env reset pool (not stepped)


def _refs(roots):
    """Paths (root index, (kind, key), (kind, key), ...) of every tensor reachable from the roots. Keys are names,
    not object identities, so a container the module replaces (self.hold = [...]) keeps its paths."""
    out, seen = [], set()

    def children(obj):
        if isinstance(obj, dict):
            return [(("item", k), v) for k, v in obj.items()]
        if isinstance(obj, list):
            return [(("item", i), v) for i, v in enumerate(obj)]
        if isinstance(obj, tuple):          # objects inside tuples (their state can change); tensors held directly in a
            return [(("item", i), v) for i, v in enumerate(obj) if not torch.is_tensor(v)]   # tuple cannot be rebound
        if hasattr(obj, "__dict__") and type(obj).__module__.split(".")[0] not in _FOREIGN:
            skip = _SKIP_ATTRS | set(getattr(obj, "_graph_static", ()))
            return [(("attr", k), v) for k, v in vars(obj).items() if k not in skip]
        return []

    def visit(obj, path):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        for step, v in children(obj):
            if torch.is_tensor(v):
                out.append(path + (step,))
            elif isinstance(v, (dict, list, tuple)) or hasattr(v, "__dict__"):
                visit(v, path + (step,))
    for i, r in enumerate(roots):
        visit(r, (i,))
    return out


def _nav(roots, path):
    o = roots[path[0]]
    for kind, k in path[1:-1]:
        o = getattr(o, k) if kind == "attr" else o[k]
    return o


def _get(roots, path):
    o, (kind, k) = _nav(roots, path), path[-1]
    return getattr(o, k) if kind == "attr" else o[k]


def _set(roots, path, v):
    o, (kind, k) = _nav(roots, path), path[-1]
    if kind == "attr":
        setattr(o, k, v)
    else:
        o[k] = v


class StateGraph:
    def __init__(self, roots, fn, generators=(), warmup=2):
        self.roots, self.fn, self.gens, self.warmup = list(roots), fn, list(generators), warmup
        self.graph = None

    def _copy_back(self):
        """Point every reference back at its buffer, copying new values in (graph body and rebind())."""
        buf_ids = {id(b) for b in self.buf.values()}
        pend = []
        for path in _refs(self.roots):
            if path not in self.buf:
                raise RuntimeError(f"tensor reference created after capture: {path}")
            cur, b = _get(self.roots, path), self.buf[path]
            if cur is not b:
                pend.append((path, b, cur.clone() if id(cur) in buf_ids else cur))
        for path, b, v in pend:
            b.copy_(v.to(b.dtype))
            _set(self.roots, path, b)

    def rebind(self):
        if self.graph is not None:
            self._copy_back()

    def capture(self):
        saved = {p: _get(self.roots, p).clone() for p in _refs(self.roots)}
        gstates = [g.get_state() for g in self.gens]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(self.warmup):
                self.fn()
        torch.cuda.current_stream().wait_stream(s)
        # every reference gets its own buffer holding the pre-warm-up value (or, for tensors the warm-up created,
        # its current one): tensors shared by several references (roll-rad is phi-rad, prop.n1 is the n1 property,
        # views of the command) would otherwise be overwritten by each other's copy-back
        self.buf = {}
        for p in _refs(self.roots):
            b = saved[p] if p in saved else _get(self.roots, p).clone()
            _set(self.roots, p, b)
            self.buf[p] = b
        for g, st in zip(self.gens, gstates):
            g.set_state(st)
        self.graph = torch.cuda.CUDAGraph()
        for g in self.gens:
            self.graph.register_generator_state(g)
        with torch.cuda.graph(self.graph):
            self.fn()
            self._copy_back()
        # capture recorded the kernels without running them: leave the references on the buffers (done above)

    def run(self):
        if self.graph is None:
            self.capture()
        self.graph.replay()
