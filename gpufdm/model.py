"""Where the aircraft definition comes from: the XML files bundled with the installed jsbsim package.

The XML is not copied into this repo (it carries its own license); it is read at run time, so the port always
uses byte-for-byte the files real JSBSim uses (golden/manifest.json records the F-16's sha256).

    ac = load_aircraft("f15")       # aircraft/f15/f15.xml with every file= include resolved as FGFDMExec::LoadModel does
    ac.root                         # <fdm_config>
    ac.systems                      # <system>..., <autopilot>, <flight_control>: FGFCS load (= run) order
    ac.engines                      # per <engine>: dict(el, doc, thruster_el, thruster_doc)

JSBSIM_AIRCRAFT_PATH (optional): a directory holding <name>/<name>.xml to use instead of the bundled one, the same
as FGFDMExec.set_aircraft_path(). Unset = the bundled files (the golden data were recorded with them).

Include resolution (JSBSim 1.3.1, FGModelLoader::Open + FGModel::Upload): an element with file="x" loads x.xml;
when the loaded document has the same tag (a <system> file, an <aerodynamics> file ...) its attributes are merged
into the element (the element's own win) and its children are appended after the element's own; when the tag
differs (an <engine> file holds <turbine_engine>, a <thruster> file <direct>/<nozzle>/<propeller>) the document
becomes the element's last child. Lookup: the aircraft directory; for engines and thrusters then
<aircraft>/{Engines,engines,Engine,engine} and the jsbsim engine/ directory (FGPropulsion::FindFullPathName);
for <system> then <aircraft>/{Systems,systems} and the jsbsim systems/ directory (FGFCS::FindFullPathName).
"""
import os

from gpufdm.xmlfn import load_xml


def jsbsim_root():
    import jsbsim
    return os.path.dirname(jsbsim.__file__)


def aircraft_path():
    """Directory that holds <name>/<name>.xml: JSBSIM_AIRCRAFT_PATH if set, else the jsbsim package's aircraft/."""
    return os.environ.get("JSBSIM_AIRCRAFT_PATH") or os.path.join(jsbsim_root(), "aircraft")


def _check(d, name):
    p = os.path.join(d, name)
    if not p.endswith(".xml"):
        p += ".xml"
    return p if os.path.exists(p) else None


def _find(acdir, name, kind):
    if os.path.isabs(name):
        return name
    p = _check(acdir, name)
    if p:
        return p
    if kind == "engine":
        dirs = [os.path.join(acdir, d) for d in ("Engines", "engines", "Engine", "engine")]
        dirs.append(os.path.join(jsbsim_root(), "engine"))
    elif kind == "system":
        dirs = [os.path.join(acdir, d) for d in ("Systems", "systems")] + [os.path.join(jsbsim_root(), "systems")]
    else:
        dirs = []
    for d in dirs:
        p = _check(d, name)
        if p:
            return p
    raise FileNotFoundError(f"{name} (looked in {acdir} and the {kind} directories)")


def _include(el, acdir, kind):
    """FGModelLoader::Open + the merge in FGModel::Upload; returns the document element."""
    fname = el.get("file")
    if not fname:
        return el
    doc = load_xml(_find(acdir, fname, kind))
    if doc.tag != el.tag:
        el.append(doc)
        return doc
    for k, v in doc.attrib.items():            # Element::MergeAttributes: keep the element's own value
        if k not in el.attrib:
            el.set(k, v)
    for c in list(doc):
        el.append(c)
    return el


class Aircraft:
    def __init__(self, name, path=None):
        self.name = name
        self.dir = os.path.join(path or aircraft_path(), name)
        self.path = os.path.join(self.dir, name + ".xml")
        self.root = load_xml(self.path)
        r = self.root
        for tag in ("metrics", "mass_balance", "ground_reactions", "external_reactions", "buoyant_forces",
                    "aerodynamics", "propulsion"):
            el = r.find(tag)
            if el is not None:
                _include(el, self.dir, "model")
        self.systems = []
        for el in r.findall("system"):
            _include(el, self.dir, "system")
            self.systems.append(el)
        for tag in ("autopilot", "flight_control"):
            el = r.find(tag)
            if el is not None:
                _include(el, self.dir, "model")
                self.systems.append(el)
        self.engines = []
        prop = r.find("propulsion")
        if prop is not None:
            for el in prop.findall("engine"):
                doc = _include(el, self.dir, "engine")
                th = el.find("thruster")
                tdoc = _include(th, self.dir, "engine") if th is not None else None
                if tdoc is th and th is not None:     # inline thruster: <thruster><direct/></thruster>
                    kids = [c for c in th if c.tag in ("direct", "nozzle", "propeller", "rotor")]
                    tdoc = kids[0] if kids else None
                if doc is el:                         # inline engine definition
                    kids = [c for c in el if c.tag.endswith("_engine")]
                    doc = kids[0] if kids else None
                self.engines.append(dict(el=el, doc=doc, thruster_el=th, thruster_doc=tdoc))


_CACHE = {}


def load_aircraft(name="f16"):
    """Parsed once per (path, name); callers must not modify the tree."""
    key = (aircraft_path(), name)
    if key not in _CACHE:
        _CACHE[key] = Aircraft(name)
    return _CACHE[key]


def list_aircraft():
    """Names of the aircraft directories holding <name>/<name>.xml with an <fdm_config> root."""
    out = []
    base = aircraft_path()
    for d in sorted(os.listdir(base)):
        p = os.path.join(base, d, d + ".xml")
        if os.path.exists(p):
            try:
                if load_xml(p).tag == "fdm_config":
                    out.append(d)
            except Exception:
                pass
    return out


def f16_path():
    return os.path.join(aircraft_path(), "f16", "f16.xml")


def f16_root():
    return load_xml(f16_path())


def engine_root(name="F100-PW-229"):
    return load_xml(os.path.join(jsbsim_root(), "engine", name + ".xml"))
