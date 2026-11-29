"""Where the aircraft definition comes from: the f16.xml bundled with the installed jsbsim package.

The XML is not copied into this repo (it carries its own license); it is read at run time, so the port always
uses byte-for-byte the file real JSBSim uses (golden/manifest.json records its sha256).

JSBSIM_AIRCRAFT_PATH (optional): a directory holding f16/f16.xml to use instead of the bundled one, the same as
FGFDMExec.set_aircraft_path(). Unset = the bundled file (the golden data were recorded with it).
"""
import os

from gpufdm.xmlfn import load_xml


def jsbsim_root():
    import jsbsim
    return os.path.dirname(jsbsim.__file__)


def aircraft_path():
    """Directory that holds f16/: JSBSIM_AIRCRAFT_PATH if set, else the jsbsim package's aircraft/."""
    return os.environ.get("JSBSIM_AIRCRAFT_PATH") or os.path.join(jsbsim_root(), "aircraft")


def f16_path():
    return os.path.join(aircraft_path(), "f16", "f16.xml")


def f16_root():
    return load_xml(f16_path())


def engine_root(name="F100-PW-229"):
    return load_xml(os.path.join(jsbsim_root(), "engine", name + ".xml"))
