"""Aircraft variants for the options no bundled aircraft uses, checked against real JSBSim with tools/vs_jsbsim.py.

    python tools/variants.py --out /tmp/variants [--frames 900] [--only turbine_opts,aero_axial]

Each variant is the F-15 (aircraft/f15; the piston ones the Cessna 172P or the P-51D) copied into a temporary
aircraft directory and edited (XML, as a user would): piston engine options (computed bsfc, units, starter, friction,
oil, custom COMBUSTION / MIXTURE tables, automatic boost switching, boost override, takeoff boost, boost loss, an
invalid boost speed), propeller options (gear ratio, Ct/Cp factors, manual pitch, sense -1, P-factor, thruster
orientation and location, propeller version 2), turbine options (water injection with its timer, disable-windmill, N1/N2 spool functions, tsfc/atsfc
functions, bleed, augmethod 0 and 1), other aerodynamic axis systems and frames (AXIAL/SIDE/NORMAL, X/Y/Z in the default BODY frame, X/Y/Z in the
STABILITY frame with WIND-frame moments, STABILITY moments), apply_at_cg functions, aero_ref_pt_shift_x,
alphalimits and hysteresis_limits, point-mass shapes, tank radius and drain location, KG / M units, fuel dump.
JSBSIM_AIRCRAFT_PATH points both JSBSim (golden/driver.py) and gpufdm at the directory. Every variant writes
<out>/<variant>.log and a probe file for tools/branch_coverage.py.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def jsbsim_dir():
    import jsbsim
    return os.path.dirname(jsbsim.__file__)


def _el(tag, text=None, **attrib):
    e = ET.Element(tag, attrib)
    if text is not None:
        e.text = str(text)
    return e


def _fn(name, body_xml, **attrib):
    f = ET.fromstring(f'<function name="{name}">{body_xml}</function>')
    for k, v in attrib.items():
        f.set(k, v)
    return f


def _engine_variant(src, edits):
    """Edit an engine / propeller file: set (tag -> value, or (value, unit)), functions (any elements appended),
    remove (tags or ElementTree paths like "table[@name='CT_MACH']"), attrib (root attributes)."""
    eng = ET.parse(src).getroot()
    for tag, val in edits.get("set", {}).items():
        e = eng.find(tag)
        if e is None:
            e = _el(tag)
            eng.append(e)
        if isinstance(val, tuple):
            val, unit = val
            e.set("unit", unit)
        e.text = f" {val} "
    for f in edits.get("functions", []):
        eng.append(f)
    for tag in edits.get("remove", []):
        for e in eng.findall(tag):
            eng.remove(e)
    for k, v in edits.get("attrib", {}).items():
        eng.set(k, v)
    return eng


def _piston_files(root, acdir, engine_edits=None, prop_edits=None, eng_src=None, prop_src=None):
    """Write an edited copy of the first engine's file (and its propeller file) into <acdir>/Engines and point the
    aircraft at them."""
    os.makedirs(os.path.join(acdir, "Engines"), exist_ok=True)
    for eng_el in root.find("propulsion").findall("engine"):
        th = eng_el.find("thruster")
        for el, edits, key, srcs in ((eng_el, engine_edits, "engine", eng_src), (th, prop_edits, "prop", prop_src)):
            if edits is None:
                continue
            name = el.get("file")
            cand = [os.path.join(acdir, "Engines", name + ".xml"), os.path.join(jsbsim_dir(), "engine", name + ".xml")]
            src = next(c for c in cand if os.path.exists(c))
            new = name + "-var"
            ET.ElementTree(_engine_variant(src, edits)).write(os.path.join(acdir, "Engines", new + ".xml"))
            el.set("file", new)


MACH_TABLE = """<table><independentVar lookup="row">velocities/mach</independentVar><tableData>
  0.0 {a}
  0.6 {b}
  1.2 {c} </tableData></table>"""


def variants():
    """name → (edit function(root, acdir), extra vs_jsbsim args)."""
    V = {}

    def turbine_opts(root, acdir, augmethod="1"):
        os.makedirs(os.path.join(acdir, "Engines"), exist_ok=True)
        eng = _engine_variant(os.path.join(jsbsim_dir(), "engine", "F100-PW-229.xml"), {
            "set": {"injected": 1, "injection-time": 5, "injection-N1-inc": 2, "injection-N2-inc": 1.5,
                    "disable-windmill": 1, "bleed": 0.03, "augmethod": augmethod},
            "functions": [
                _fn("Injection", MACH_TABLE.format(a=1.20, b=1.15, c=1.05)),
                _fn("N1SpoolUp", MACH_TABLE.format(a=12, b=15, c=18)),
                _fn("N1SpoolDown", MACH_TABLE.format(a=25, b=30, c=35)),
                _fn("N2SpoolUp", MACH_TABLE.format(a=14, b=16, c=20)),
                _fn("N2SpoolDown", MACH_TABLE.format(a=30, b=33, c=36)),
            ]})
        tsfc = eng.find("tsfc")
        tsfc.text = None
        tsfc.append(ET.fromstring("<product><v>0.74</v>" + MACH_TABLE.format(a=1.0, b=1.05, c=1.1)
                                  + "</product>"))           # FGFunction(tsfc element): the operation is its child
        atsfc = eng.find("atsfc")
        atsfc.text = None
        atsfc.append(ET.fromstring("<product><v>2.05</v>" + MACH_TABLE.format(a=1.0, b=1.02, c=1.06)
                                   + "</product>"))
        ET.ElementTree(eng).write(os.path.join(acdir, "Engines", "F100-var.xml"))
        for e in root.find("propulsion").findall("engine"):
            e.set("file", "F100-var")

    V["turbine_opts"] = (turbine_opts, ["--throttle-set", "0,0.5,1", "--hold", "180",
                                        "--event", "60:propulsion/engine/injection_cmd=1",
                                        "--event", "60:propulsion/engine[1]/injection_cmd=1",
                                        "--event", "700:propulsion/cutoff_cmd=1"])
    V["turbine_aug0"] = (lambda r, d: turbine_opts(r, d, "0"), ["--throttle-set", "0,1", "--hold", "240"])

    def axes(root, mapping, frames=None):
        aero = root.find("aerodynamics")
        for ax in aero.findall("axis"):
            n = ax.get("name")
            if n in mapping:
                ax.set("name", mapping[n])
            if frames and n in frames:
                ax.set("frame", frames[n])

    V["aero_axial"] = (lambda r, d: axes(r, {"DRAG": "AXIAL", "LIFT": "NORMAL"}), [])
    V["aero_body"] = (lambda r, d: axes(r, {"DRAG": "X", "SIDE": "Y", "LIFT": "Z"}), ["--frames", "300"])
    V["aero_stability"] = (lambda r, d: axes(r, {"DRAG": "X", "SIDE": "Y", "LIFT": "Z"},
                                               {"DRAG": "STABILITY", "SIDE": "STABILITY", "LIFT": "STABILITY",
                                                "ROLL": "WIND", "PITCH": "WIND", "YAW": "WIND"}), [])
    V["aero_moment_stab"] = (lambda r, d: axes(r, {}, {"ROLL": "STABILITY", "PITCH": "STABILITY",
                                                       "YAW": "STABILITY"}), [])

    def aero_extras(root, acdir):
        aero = root.find("aerodynamics")
        aero.insert(0, ET.fromstring('<alphalimits unit="DEG"><min>-10</min><max>18</max></alphalimits>'))
        aero.insert(1, ET.fromstring('<hysteresis_limits unit="DEG"><min>8</min><max>14</max></hysteresis_limits>'))
        aero.insert(2, ET.fromstring('<aero_ref_pt_shift_x><function><product><v>0.02</v>'
                                     '<p>velocities/mach</p></product></function></aero_ref_pt_shift_x>'))
        for ax in aero.findall("axis"):
            if ax.get("name") == "DRAG":
                ax.append(_fn("aero/coefficient/CD-at-cg", "<product><p>aero/qbar-area</p><v>0.003</v>"
                              "<p>aero/stall-hyst-norm</p></product>", apply_at_cg="true"))
            if ax.get("name") == "LIFT":
                ax.append(_fn("aero/coefficient/CL-at-cg", "<product><p>aero/qbar-area</p><v>-0.01</v>"
                              "<p>systems/stall-warn-norm</p></product>", apply_at_cg="true"))

    V["aero_extras"] = (aero_extras, ["--vc", "150:250", "--elevator-bias", "-0.6", "--amp", "0.4"])

    def mass(root, acdir):
        mb = root.find("mass_balance")
        for i, (shape, extra) in enumerate((("tube", '<radius unit="FT">1</radius><length unit="FT">6</length>'),
                                            ("cylinder", '<radius unit="M">0.4</radius><length unit="M">2</length>'),
                                            ("sphere", '<radius unit="FT">1.5</radius>'),
                                            ("ball", '<radius unit="IN">10</radius>'))):
            mb.append(ET.fromstring(f'<pointmass name="pm{i}"><weight unit="KG">{150 + 40 * i}</weight>'
                                    f'<location unit="M"><x>{-6 + i}</x><y>{0.5 * i}</y><z>0.2</z></location>'
                                    f'<form shape="{shape}">{extra}</form></pointmass>'))
        mb.append(ET.fromstring('<pointmass name="pmJ"><weight unit="LBS">300</weight><location unit="IN"><x>-200</x>'
                                '<y>10</y><z>0</z></location><ixx unit="SLUG*FT2">40</ixx><iyy unit="KG*M2">60</iyy>'
                                '<izz unit="SLUG*FT2">30</izz><ixz unit="SLUG*FT2">5</ixz></pointmass>'))
        for i, t in enumerate(root.find("propulsion").findall("tank")):
            t.append(ET.fromstring(f'<radius unit="IN">{20 + 5 * i}</radius>'))
            t.append(ET.fromstring(f'<drain_location unit="IN"><x>-220</x><y>{(-1) ** i * 30}</y><z>-5</z>'
                                   f'</drain_location>'))
            t.append(ET.fromstring('<inertia_factor>0.7</inertia_factor>'))
            t.append(ET.fromstring('<unusable-volume unit="GAL">20</unusable-volume>'))

    V["mass_shapes"] = (mass, ["--throttle-set", "1"])

    def dump(root, acdir):
        prop = root.find("propulsion")
        prop.append(ET.fromstring('<dump-rate unit="LBS/MIN">3000</dump-rate>'))
        for t in prop.findall("tank"):
            t.append(ET.fromstring('<standpipe unit="LBS">1500</standpipe>'))

    V["fuel_dump"] = (dump, ["--event", "30:propulsion/fuel_dump=1", "--frames", "1800"])

    # ---- piston engines and propellers
    START = ["--alt", "3000:9000", "--vc", "20:40", "--frames", "1500", "--hold", "90", "--throttle-set", "0.3,0.6,1",
             "--event", "60:propulsion/engine/set-running=0", "--event", "60:propulsion/magneto_cmd=0",
             "--event", "300:propulsion/magneto_cmd=3", "--event", "300:propulsion/starter_cmd=1",
             "--event", "700:propulsion/magneto_cmd=1", "--event", "900:propulsion/magneto_cmd=3",
             "--event", "1000:propulsion/starter_cmd=0", "--rand-prop"]
    FLIGHT = ["--alt", "3000:12000", "--vc", "60:130", "--frames", "1200", "--hold", "60", "--rand-prop"]

    def piston_cfg(root, acdir):
        _piston_files(root, acdir, {
            "remove": ["bsfc"],
            "set": {"man-press-lag": 0.0, "displacement": (5244.0, "CC"), "ram-air-factor": 0.9,
                    "cooling-factor": 0.7, "air-intake-impedance-factor": 0.3, "starter-torque": 90,
                    "starter-rpm": 500, "static-friction": (1.0, "HP"), "dynamic-fmep": 17000,
                    "static-fmep": 45000, "compression-ratio": 9.0, "volumetric-efficiency": 0.9,
                    "peak-piston-speed": 90, "cylinder-head-mass": (3.0, "KG"), "cylinders": 6,
                    "bore": (5.0, "IN"), "stroke": (4.0, "IN"), "oil-pressure-relief-valve-psi": 70,
                    "oil-pressure-rpm-max": 2000, "oil-viscosity-index": 0.3, "design-oil-temp-degK": 360,
                    "sparkfaildrop": 0.4}}, eng_src="eng_io320")

    V["pst_cfg"] = (piston_cfg, START, "c172p")
    V["pst_cfg_flight"] = (piston_cfg, FLIGHT, "c172p")

    def piston_tables(root, acdir):
        comb = ET.fromstring('<table name="COMBUSTION" type="internal"><tableData>\n0.0 0.95\n1.0 0.97\n1.3 0.7\n'
                             '2.0 0.4\n</tableData></table>')
        mix = ET.fromstring('<table name="MIXTURE" type="internal"><tableData>\n0.05 0.0\n0.08 1.0\n0.09 0.98\n'
                            '0.125 0.0\n</tableData></table>')
        _piston_files(root, acdir, {"functions": [comb, mix], "set": {"man-press-lag": 0.3}})

    V["pst_tables"] = (piston_tables, FLIGHT, "c172p")

    def prop_geo(root, acdir):
        th = root.find("propulsion").find("engine").find("thruster")
        th.find("sense").text = " -1 "
        th.find("p_factor").text = " 8 "
        orient = th.find("orient")
        orient.find("roll").text, orient.find("pitch").text, orient.find("yaw").text = " 1.0 ", " 3.0 ", " -2.0 "
        loc = th.find("location")
        loc.find("y").text, loc.find("z").text = " 12 ", " 30 "
        _piston_files(root, acdir, prop_edits={"attrib": {"version": "2.0"}, "set": {
            "gearratio": 1.5, "ct_factor": 1.1, "cp_factor": 0.9}}, prop_src="prop_75in2f")

    V["pst_prop_geo"] = (prop_geo, FLIGHT, "c172p")

    def prop_nomach(root, acdir):
        _piston_files(root, acdir, prop_edits={"remove": ["table[@name='CT_MACH']", "table[@name='CP_MACH']"]})

    V["pst_prop_nomach"] = (prop_nomach, FLIGHT + ["--vc", "100:160"], "c172p")

    def prop_vpitch(root, acdir):
        for e in root.find("propulsion").findall("engine"):
            e.find("thruster").set("file", "prop_81in2v")

    V["pst_prop_vpitch"] = (prop_vpitch, FLIGHT + ["--event", "400:fcs/feather-cmd-norm=1",
                                                   "--event", "800:fcs/feather-cmd-norm=0"], "c172p")

    def prop_manual(root, acdir):
        for e in root.find("propulsion").findall("engine"):
            e.find("thruster").set("file", "prop_81in2v")
        _piston_files(root, acdir, prop_edits={"remove": ["maxrpm"]})

    V["pst_prop_manual"] = (prop_manual, ["--alt", "3000:12000", "--vc", "60:130", "--frames", "1200", "--hold", "60",
                                          "--event", "100:propulsion/engine/blade-angle=20",
                                          "--event", "500:propulsion/engine/blade-angle=28",
                                          "--event", "800:propulsion/engine/constant-speed-mode=1"], "c172p")

    BOOST = ["--alt", "3000:32000", "--vc", "150:350", "--frames", "1800", "--hold", "120",
             "--throttle-set", "0,0.5,1", "--rand-prop"]

    def boost(edits):
        return lambda root, acdir: _piston_files(root, acdir, edits)

    V["pst_boost_auto"] = (boost({"set": {"boostmanual": 0}}), BOOST, "p51d")
    V["pst_boost_override"] = (boost({"set": {"boostmanual": 0, "boostoverride": 1}}), BOOST, "p51d")
    V["pst_boost_takeoff"] = (boost({"set": {"boostmanual": 0, "takeoffboost": (70, "INHG")}}), BOOST, "p51d")
    V["pst_boost_loss"] = (boost({"set": {"boostmanual": 0, "boost-loss-factor": 0.3}}), BOOST, "p51d")
    def boost_free(edits):
        """The P-51D's own systems file writes propulsion/engine/boost-speed (altitude switch) over the engine's
        automatic boost control: send that output elsewhere so the engine's own up/down switching runs."""
        def f(root, acdir):
            _piston_files(root, acdir, edits)
            fn = os.path.join(acdir, "Systems", "propulsion.xml")
            txt = open(fn).read()
            assert "<output> propulsion/engine/boost-speed </output>" in txt
            open(fn, "w").write(txt.replace("<output> propulsion/engine/boost-speed </output>",
                                            "<output> systems/engine/boost-speed-unused </output>"))
        return f

    V["pst_boost_dive"] = (boost_free({"set": {"boostmanual": 0}}),
                           ["--alt", "9500:12000", "--vc", "150:250", "--frames", "2400", "--hold", "300",
                            "--elevator-bias", "0.9", "--amp", "0.1", "--throttle-set", "0.6,1", "--n", "4"], "p51d")
    V["pst_boost_bad"] = (boost({"set": {"ratedboost2": (0, "INHG")}}), BOOST, "p51d")
    V["pst_boost_manual_events"] = (boost({}), BOOST + ["--event", "300:propulsion/engine/boost-speed=1",
                                                          "--event", "900:propulsion/engine/boost-speed=0"], "p51d")
    # ---- turboprop (the L410: two M601 engines with a reversing constant-speed propeller)
    TPR = ["--alt", "4000:12000", "--vc", "100:150", "--frames", "1200", "--hold", "60", "--rand-prop",
           "--throttle-set", "0,0.5,0.8,1"]
    TPR_START = ["--event", "5:propulsion/active_engine=-1", "--event", "20:propulsion/cutoff_cmd=1",
                 "--event", "20:propulsion/engine/set-running=0", "--event", "20:propulsion/engine[1]/set-running=0",
                 "--event", "100:propulsion/starter_cmd=1", "--event", "400:propulsion/cutoff_cmd=0"]
    TPR_REV = ["--event", "300:propulsion/engine/reverser=1", "--event", "300:propulsion/engine[1]/reverser=1",
               "--event", "800:propulsion/engine/reverser=0", "--event", "800:propulsion/engine[1]/reverser=0"]

    def tpr(edit):
        def f(root, acdir):
            os.makedirs(os.path.join(acdir, "Engines"), exist_ok=True)
            eng = ET.parse(os.path.join(jsbsim_dir(), "engine", "engtm601.xml")).getroot()
            edit(eng)
            ET.ElementTree(eng).write(os.path.join(acdir, "Engines", "engtm601-var.xml"))
            for e in root.find("propulsion").findall("engine"):
                e.set("file", "engtm601-var")
        return f

    def _set(eng, tag, val):
        e = eng.find(tag)
        if e is None:
            e = _el(tag)
            eng.append(e)
        e.text = f" {val} "

    def _rm(eng, *tags):
        for t in tags:
            for e in eng.findall(t):
                eng.remove(e)

    def tpr_fnvc(eng):
        tab = next(t for t in eng.findall("table") if t.get("name") == "EnginePowerVC")
        eng.remove(tab)
        fn = ET.Element("function", {"name": "EnginePowerVC"})
        fn.append(tab)
        tab.attrib.pop("name")
        eng.append(fn)
        _rm(eng, "ielumaxtorque", "maxstartingtime")

    V["tpr_fn_vc"] = (tpr(tpr_fnvc), TPR + TPR_START + TPR_REV, "L410")

    def tpr_ce(eng):
        eng.append(ET.fromstring("<table name='CombustionEfficiency_N1' type='internal'><tableData>"
                                 "\n 0 0.1\n 60 0.3\n 90 0.6\n 100 1.0\n 110 2.0\n </tableData></table>"))
        for t, v in (("betarangeend", 40), ("reversemaxpower", 80), ("n1idle_max_delay", 0.5), ("startern1", 30),
                     ("maxstartingtime", 0), ("idlen1", 55), ("maxn1", 102), ("itt_delay", 0.2)):
            _set(eng, t, v)

    V["tpr_ce_table"] = (tpr(tpr_ce), TPR + TPR_START + TPR_REV, "L410")
    V["tpr_ielu_low"] = (tpr(lambda eng: _set(eng, "ielumaxtorque", 300)), TPR, "L410")

    def tpr_minimal(eng):
        _rm(eng, "ielumaxtorque", "betarangeend", "reversemaxpower", "maxstartingtime", "idlen1", "maxn1",
            "n1idle_max_delay", "itt_delay")

    V["tpr_minimal"] = (tpr(tpr_minimal), TPR + TPR_START + TPR_REV, "L410")
    # ---- rocket engines (x24b: XLR-99 liquid engine with an oxidizer and a fuel tank)
    RKT = ["--alt", "20000:40000", "--vc", "250:400", "--frames", "900", "--hold", "60", "--throttle-set", "0,0.3,0.6,1"]

    def rkt(edit, ac_edit=None):
        def f(root, acdir):
            os.makedirs(os.path.join(acdir, "Engines"), exist_ok=True)
            eng = ET.parse(os.path.join(jsbsim_dir(), "engine", "XLR99.xml")).getroot()
            edit(eng)
            ET.ElementTree(eng).write(os.path.join(acdir, "Engines", "XLR99-var.xml"))
            for e in root.find("propulsion").findall("engine"):
                e.set("file", "XLR99-var")
            if ac_edit:
                ac_edit(root.find("propulsion"))
        return f

    def rkt_isp(eng):
        _rm(eng, "isp")
        isp = ET.fromstring("<isp><function><sum><value>240</value><product><value>20</value><difference><value>1</value>"
                            "<quotient><property>atmosphere/P-psf</property><value>2116</value></quotient>"
                            "</difference></product></sum></function></isp>")
        eng.insert(0, isp)
        _set(eng, "minthrottle", 0.2)
        _set(eng, "maxthrottle", 0.9)

    V["rkt_isp_function"] = (rkt(rkt_isp), RKT, "x24b")

    def rkt_flow(eng):
        _rm(eng, "slfuelflowmax", "sloxiflowmax")
        _set(eng, "propflowmax", 196.7)
        _set(eng, "mixtureratio", 1.15)

    V["rkt_propflowmax"] = (rkt(rkt_flow), RKT + ["--event", "200:propulsion/engine/mixture-ratio=1.5"], "x24b")

    def two_tanks(prop):
        for t in prop.findall("tank"):
            t.find("contents").text = " 60 "
            ET.SubElement(t, "unusable-volume", {"unit": "GAL"}).text = " 1 "
        for typ, loc in (("OXIDIZER", 288), ("FUEL", 288)):
            t = ET.fromstring(f"<tank type='{typ}'><location unit='IN'><x>{loc}</x><y>0</y><z>0</z></location>"
                              f"<capacity unit='LBS'>2000</capacity><contents unit='LBS'>2000</contents>"
                              f"<priority>2</priority></tank>")
            prop.append(t)
        eng = prop.find("engine")
        for n in (2, 3):
            f = ET.Element("feed")
            f.text = str(n)
            eng.insert(len(eng.findall("feed")), f)

    V["rkt_two_tanks"] = (rkt(lambda eng: None, two_tanks), RKT + ["--throttle-set", "1"], "x24b")
    V["tpr_reverse_full"] = (tpr(tpr_minimal), ["--alt", "4000:12000", "--vc", "100:150", "--frames", "900", "--hold", "300",
                                                "--throttle-set", "1"] + TPR_REV, "L410")

    # ---- N-dimensional nested tables (FGTable ND): a drag term looked up in a 4D / 5D table on f15
    def nd_table(dims):
        keys = [("row", "aero/alpha-deg", [-10, 0, 10, 30]), ("column", "aero/beta-deg", [-20, 0, 20]),
                ("table", "velocities/vc-kts", [100, 250, 400]), ("axis4", "position/h-sl-ft", [0, 10000, 30000]),
                ("axis5", "fcs/elevator-pos-norm", [-1, 0, 1])][:dims]

        def f(root, acdir):
            val = [0]

            def leaf():
                cols, rows = keys[1][2], keys[0][2]
                txt = "\n   " + " ".join(f"{c:g}" for c in cols) + "\n"
                for r in rows:
                    val[0] += 1
                    txt += f"{r:g} " + " ".join(f"{0.0007 * (val[0] + 3 * j) ** 0.5:.6f}" for j in range(len(cols))) + "\n"
                return txt

            def slices(level):                                # slices along axis `level` (>= 2) of the table
                return "".join(f'<tableData breakPoint="{bp}">' + (leaf() if level == 2 else slices(level - 1)) +
                               "</tableData>" for bp in keys[level][2])
            tab = "<table>" + "".join(f'<independentVar lookup="{lk}">{p}</independentVar>' for lk, p, _ in keys)
            tab += slices(dims - 1)
            tab += "</table>"
            drag = ET.fromstring('<axis name="DRAG"><function name="aero/coefficient/CDnd"><product>'
                                 '<property>aero/qbar-psf</property><property>metrics/Sw-sqft</property>' + tab +
                                 '</product></function></axis>')
            root.find("aerodynamics").append(drag)
        return f

    V["tbl_nd3"] = (nd_table(3), ["--n", "3", "--frames", "600", "--hold", "40"], "f15")
    V["tbl_nd4"] = (nd_table(4), ["--n", "3", "--frames", "600", "--hold", "40"], "f15")
    V["tbl_nd5"] = (nd_table(5), ["--n", "3", "--frames", "600", "--hold", "40"], "f15")
    # ---- turbine engine driving a propeller (C130's t56: FGTurbine hands its thrust to FGPropeller as the power)
    TP = ["--alt", "3000:20000", "--vc", "150:300", "--frames", "900", "--hold", "90"]

    def tprop(**prop_set):
        def f(root, acdir):
            _piston_files(root, acdir, prop_edits={"set": prop_set})
        return f

    V["tprop_slow"] = (tprop(ixx=400), TP, "C130")
    V["tprop_slower_gov"] = (tprop(ixx=150, minrpm=900, maxrpm=1300), TP, "C130")
    # ---- electric motor (c172p with its piston engine replaced by an electric one)
    def electric(power, direct=False):
        def f(root, acdir):
            os.makedirs(os.path.join(acdir, "Engines"), exist_ok=True)
            ET.ElementTree(ET.fromstring(f"<electric_engine name='e'><power unit='WATTS'>{power}</power></electric_engine>")
                           ).write(os.path.join(acdir, "Engines", "electric-var.xml"))
            for e in root.find("propulsion").findall("engine"):
                e.set("file", "electric-var")
                if direct:
                    e.find("thruster").set("file", "direct")
        return f

    V["elec_prop"] = (electric(150000), ["--alt", "3000:12000", "--vc", "60:130", "--frames", "900", "--hold", "60",
                                         "--rand-prop"], "c172p")
    V["elec_default_power"] = (lambda r, d: electric(745.7)(r, d), ["--alt", "3000:12000", "--vc", "60:130",
                                                                    "--frames", "600", "--hold", "60"], "c172p")
    V["elec_direct"] = (electric(150000), ["--alt", "3000:12000", "--vc", "200:300", "--frames", "600",
                                           "--hold", "60"], "f15")
    return V


def build(base, name, edit, aircraft="f15"):
    src = os.path.join(jsbsim_dir(), "aircraft", aircraft)
    dst = os.path.join(base, name)
    shutil.copytree(src, dst)
    os.rename(os.path.join(dst, aircraft + ".xml"), os.path.join(dst, name + ".xml"))
    tree = ET.parse(os.path.join(dst, name + ".xml"))
    edit(tree.getroot(), dst)
    tree.write(os.path.join(dst, name + ".xml"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=900)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--only", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    V = variants()
    names = a.only.split(",") if a.only else list(V)
    base = tempfile.mkdtemp(prefix="gpufdm_variants_")
    procs = []
    for n in names:
        build(base, n, V[n][0], V[n][2] if len(V[n]) > 2 else "f15")
    env = dict(os.environ, JSBSIM_AIRCRAFT_PATH=base)
    for n in names:
        args = [sys.executable, os.path.join(HERE, "vs_jsbsim.py"), n, "--n", str(a.n), "--frames", str(a.frames),
                "--probe", os.path.join(a.out, n + ".json")] + V[n][1]
        procs.append((n, subprocess.Popen(args, env=env, stdout=open(os.path.join(a.out, n + ".log"), "w"),
                                          stderr=subprocess.STDOUT)))
        while sum(p.poll() is None for _, p in procs) >= a.jobs:
            procs[[p.poll() is None for _, p in procs].index(True)][1].wait()
    for n, p in procs:
        p.wait()
        lines = open(os.path.join(a.out, n + ".log")).read().splitlines()
        res = [ln.strip() for ln in lines if ln.startswith("  identical") or ln.startswith("  FIRST")]
        print(f"{n:18s} {res[0] if res else 'ERROR: ' + (lines[-1] if lines else '')}")
    shutil.rmtree(base)


if __name__ == "__main__":
    main()
