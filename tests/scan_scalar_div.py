"""Find gpufdm call sites of divisions torch rounds twice: run a test under it, get file:line counts.

    python tests/scan_scalar_div.py tests/test_atmosphere.py --device cuda --every 50

  `scalar / tensor`         everywhere: evaluated as t.reciprocal() * s          → use jsbmath.rdiv(s, t)
  `tensor / scalar` (CUDA)  a Python scalar or CPU 0-dim divisor: t * (1/s)      → use jsbmath.div(t, s)
Divisors that are exact reciprocals (±1, 2, 0.5, 4, 0.25) are not reported. Only code paths the test runs are seen.
"""
import sys, traceback, collections, runpy, torch
sites = collections.Counter()
o_r, o_t, o_it = torch.Tensor.__rtruediv__, torch.Tensor.__truediv__, torch.Tensor.__itruediv__
def where():
    fr = [f for f in traceback.extract_stack()[:-2] if "gpufdm/gpufdm" in f.filename]
    if fr: sites[f"{fr[-1].filename.split('/')[-1]}:{fr[-1].lineno}: {fr[-1].line}"] += 1
def scal(x, self):
    if not torch.is_tensor(x): return True
    return x.dim() == 0 and x.device.type == "cpu" and self.device.type == "cuda"
def r(self, other):
    if scal(other, self) and float(other) not in (1.0, -1.0): where()
    return o_r(self, other)
def t(self, other):
    if self.is_cuda and scal(other, self) and float(other) not in (1.0, -1.0, 2.0, 0.5, 4.0, 0.25): where()
    return o_t(self, other)
def it(self, other):
    if self.is_cuda and scal(other, self) and float(other) not in (1.0, -1.0, 2.0, 0.5, 4.0, 0.25): where()
    return o_it(self, other)
torch.Tensor.__rtruediv__, torch.Tensor.__truediv__, torch.Tensor.__itruediv__ = r, t, it
script = sys.argv[1]; sys.argv = sys.argv[1:]
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit:
    pass
print("\n=== scalar division sites ===")
for s, n in sorted(sites.items()): print(n, s)
