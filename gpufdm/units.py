"""JSBSim's unit conversions (the convert table of input_output/FGXMLElement.cpp, 1.3.1, generated from it) and the
Element readers that apply them: FindElementValueAsNumberConvertTo and FindElementTripletConvertTo compute
value * convert[supplied][target] (also when supplied == target: a multiplication by 1.0) and leave the value
alone when no unit is given.
"""
import math

C = {}


def _init():
    C[("M", "FT")] = 3.2808399
    C[("FT", "M")] = 1.0/C[("M", "FT")]
    C[("CM", "FT")] = 0.032808399
    C[("FT", "CM")] = 1.0/C[("CM", "FT")]
    C[("KM", "FT")] = 3280.8399
    C[("FT", "KM")] = 1.0/C[("KM", "FT")]
    C[("FT", "IN")] = 12.0
    C[("IN", "FT")] = 1.0/C[("FT", "IN")]
    C[("IN", "M")] = C[("IN", "FT")] * C[("FT", "M")]
    C[("M", "IN")] = C[("M", "FT")] * C[("FT", "IN")]
    C[("M2", "FT2")] = C[("M", "FT")]*C[("M", "FT")]
    C[("FT2", "M2")] = 1.0/C[("M2", "FT2")]
    C[("CM2", "FT2")] = C[("CM", "FT")]*C[("CM", "FT")]
    C[("FT2", "CM2")] = 1.0/C[("CM2", "FT2")]
    C[("M2", "IN2")] = C[("M", "IN")]*C[("M", "IN")]
    C[("IN2", "M2")] = 1.0/C[("M2", "IN2")]
    C[("FT2", "IN2")] = 144.0
    C[("IN2", "FT2")] = 1.0/C[("FT2", "IN2")]
    C[("IN3", "CC")] = 16.387064
    C[("CC", "IN3")] = 1.0/C[("IN3", "CC")]
    C[("FT3", "IN3")] = 1728.0
    C[("IN3", "FT3")] = 1.0/C[("FT3", "IN3")]
    C[("M3", "FT3")] = 35.3146667
    C[("FT3", "M3")] = 1.0/C[("M3", "FT3")]
    C[("LTR", "IN3")] = 61.0237441
    C[("IN3", "LTR")] = 1.0/C[("LTR", "IN3")]
    C[("GAL", "FT3")] = 0.133681
    C[("FT3", "GAL")] = 1.0/C[("GAL", "FT3")]
    C[("IN3", "GAL")] = C[("IN3", "FT3")]*C[("FT3", "GAL")]
    C[("LTR", "GAL")] = C[("LTR", "IN3")]*C[("IN3", "GAL")]
    C[("M3", "GAL")] = 1000.*C[("LTR", "GAL")]
    C[("CC", "GAL")] = C[("CC", "IN3")]*C[("IN3", "GAL")]
    C[("LBS", "KG")] = 0.45359237
    C[("KG", "LBS")] = 1.0/C[("LBS", "KG")]
    C[("SLUG", "KG")] = 14.59390
    C[("KG", "SLUG")] = 1.0/C[("SLUG", "KG")]
    C[("SLUG*FT2", "KG*M2")] = 1.35594
    C[("KG*M2", "SLUG*FT2")] = 1.0/C[("SLUG*FT2", "KG*M2")]
    C[("RAD", "DEG")] = 180.0/math.pi
    C[("DEG", "RAD")] = 1.0/C[("RAD", "DEG")]
    C[("RAD/SEC", "DEG/SEC")] = C[("RAD", "DEG")]
    C[("DEG/SEC", "RAD/SEC")] = 1.0/C[("RAD/SEC", "DEG/SEC")]
    C[("LBS/FT", "N/M")] = 14.5939
    C[("N/M", "LBS/FT")] = 1.0/C[("LBS/FT", "N/M")]
    C[("LBS/FT/SEC", "N/M/SEC")] = 14.5939
    C[("N/M/SEC", "LBS/FT/SEC")] = 1.0/C[("LBS/FT/SEC", "N/M/SEC")]
    C[("LBS/FT2/SEC2", "N/M2/SEC2")] = 47.880259
    C[("N/M2/SEC2", "LBS/FT2/SEC2")] = 1.0/C[("LBS/FT2/SEC2", "N/M2/SEC2")]
    C[("WATTS", "HP")] = 0.001341022
    C[("HP", "WATTS")] = 1.0/C[("WATTS", "HP")]
    C[("N", "LBS")] = 0.22482
    C[("LBS", "N")] = 1.0/C[("N", "LBS")]
    C[("KTS", "FT/SEC")] = 1.6878098571
    C[("FT/SEC", "KTS")] = 1.0/C[("KTS", "FT/SEC")]
    C[("M/S", "FT/S")] = 3.2808399
    C[("M/S", "KTS")] = C[("M/S", "FT/S")]/C[("KTS", "FT/SEC")]
    C[("M/SEC", "FT/SEC")] = 3.2808399
    C[("FT/S", "M/S")] = 1.0/C[("M/S", "FT/S")]
    C[("M/SEC", "FT/SEC")] = 3.2808399
    C[("FT/SEC", "M/SEC")] = 1.0/C[("M/SEC", "FT/SEC")]
    C[("KM/SEC", "FT/SEC")] = 3280.8399
    C[("FT/SEC", "KM/SEC")] = 1.0/C[("KM/SEC", "FT/SEC")]
    C[("FT*LBS", "N*M")] = 1.35581795
    C[("N*M", "FT*LBS")] = 1/C[("FT*LBS", "N*M")]
    C[("M4*SEC/KG", "FT4*SEC/SLUG")] = C[("M", "FT")]*C[("M", "FT")]* C[("M", "FT")]*C[("M", "FT")]/C[("KG", "SLUG")]
    C[("FT4*SEC/SLUG", "M4*SEC/KG")] = 1.0/C[("M4*SEC/KG", "FT4*SEC/SLUG")]
    C[("INHG", "PSF")] = 70.7180803
    C[("PSF", "INHG")] = 1.0/C[("INHG", "PSF")]
    C[("ATM", "INHG")] = 29.9246899
    C[("INHG", "ATM")] = 1.0/C[("ATM", "INHG")]
    C[("PSI", "INHG")] = 2.03625437
    C[("INHG", "PSI")] = 1.0/C[("PSI", "INHG")]
    C[("INHG", "PA")] = 3386.0
    C[("PA", "INHG")] = 1.0/C[("INHG", "PA")]
    C[("LBS/FT2", "N/M2")] = 14.5939/C[("FT", "M")]
    C[("N/M2", "LBS/FT2")] = 1.0/C[("LBS/FT2", "N/M2")]
    C[("LBS/FT2", "PA")] = C[("LBS/FT2", "N/M2")]
    C[("PA", "LBS/FT2")] = 1.0/C[("LBS/FT2", "PA")]
    C[("KG/MIN", "LBS/MIN")] = C[("KG", "LBS")]
    C[("KG/SEC", "LBS/SEC")] = C[("KG", "LBS")]
    C[("N/SEC", "LBS/SEC")] = 0.224808943
    C[("LBS/SEC", "N/SEC")] = 1.0/C[("N/SEC", "LBS/SEC")]
    C[("LBS/HP*HR", "KG/KW*HR")] = 0.6083
    C[("KG/KW*HR", "LBS/HP*HR")] = 1.0/C[("LBS/HP*HR", "KG/KW*HR")]
    C[("KG/L", "LBS/GAL")] = 8.3454045
    C[("LBS/GAL", "KG/L")] = 1.0/C[("KG/L", "LBS/GAL")]
    C[("FT3/SEC2", "M3/SEC2")] = C[("FT3", "M3")]
    C[("M3/SEC2", "FT3/SEC2")] = C[("M3", "FT3")]
    C[("M", "M")] = 1.00
    C[("KM", "KM")] = 1.00
    C[("FT", "FT")] = 1.00
    C[("IN", "IN")] = 1.00
    C[("M2", "M2")] = 1.00
    C[("FT2", "FT2")] = 1.00
    C[("IN3", "IN3")] = 1.00
    C[("CC", "CC")] = 1.0
    C[("M3", "M3")] = 1.0
    C[("FT3", "FT3")] = 1.0
    C[("LTR", "LTR")] = 1.0
    C[("GAL", "GAL")] = 1.0
    C[("KG", "KG")] = 1.00
    C[("LBS", "LBS")] = 1.00
    C[("KG*M2", "KG*M2")] = 1.00
    C[("SLUG*FT2", "SLUG*FT2")] = 1.00
    C[("DEG", "DEG")] = 1.00
    C[("RAD", "RAD")] = 1.00
    C[("DEG/SEC", "DEG/SEC")] = 1.00
    C[("RAD/SEC", "RAD/SEC")] = 1.00
    C[("LBS/FT", "LBS/FT")] = 1.00
    C[("N/M", "N/M")] = 1.00
    C[("LBS/FT/SEC", "LBS/FT/SEC")] = 1.00
    C[("N/M/SEC", "N/M/SEC")] = 1.00
    C[("LBS/FT2/SEC2", "LBS/FT2/SEC2")] = 1.00
    C[("N/M2/SEC2", "N/M2/SEC2")] = 1.00
    C[("HP", "HP")] = 1.00
    C[("WATTS", "WATTS")] = 1.00
    C[("N", "N")] = 1.00
    C[("FT/SEC", "FT/SEC")] = 1.00
    C[("KTS", "KTS")] = 1.00
    C[("M/S", "M/S")] = 1.0
    C[("M/SEC", "M/SEC")] = 1.0
    C[("KM/SEC", "KM/SEC")] = 1.0
    C[("FT*LBS", "FT*LBS")] = 1.00
    C[("N*M", "N*M")] = 1.00
    C[("M4*SEC/KG", "M4*SEC/KG")] = 1.0
    C[("FT4*SEC/SLUG", "FT4*SEC/SLUG")] = 1.0
    C[("PSI", "PSI")] = 1.00
    C[("PSF", "PSF")] = 1.00
    C[("INHG", "INHG")] = 1.00
    C[("ATM", "ATM")] = 1.0
    C[("PA", "PA")] = 1.0
    C[("N/M2", "N/M2")] = 1.00
    C[("LBS/FT2", "LBS/FT2")] = 1.00
    C[("LBS/SEC", "LBS/SEC")] = 1.00
    C[("KG/MIN", "KG/MIN")] = 1.0
    C[("LBS/MIN", "LBS/MIN")] = 1.0
    C[("N/SEC", "N/SEC")] = 1.0
    C[("LBS/HP*HR", "LBS/HP*HR")] = 1.0
    C[("KG/KW*HR", "KG/KW*HR")] = 1.0
    C[("KG/L", "KG/L")] = 1.0
    C[("LBS/GAL", "LBS/GAL")] = 1.0
    C[("FT3/SEC2", "FT3/SEC2")] = 1.0
    C[("M3/SEC2", "M3/SEC2")] = 1.0
    C[("VOLTS", "VOLTS")] = 1.0
    C[("OHMS", "OHMS")] = 1.0
    C[("AMPERES", "AMPERES")] = 1.0


_init()


def convert(value, supplied, target):
    if not supplied:
        return value
    if (supplied, target) not in C:
        raise ValueError(f"unit {supplied} cannot be converted to {target}")
    return value * C[(supplied, target)]


def number(el, tag, target, default=None):
    """FindElementValueAsNumberConvertTo(tag, target); default when the element is missing."""
    e = el.find(tag) if el is not None else None
    if e is None:
        if default is None:
            raise KeyError(tag)
        return default
    return convert(float(e.text), e.get("unit"), target)


def triplet(el, target):
    """FindElementTripletConvertTo(target): x|roll, y|pitch, z|yaw; a missing item is 0."""
    if el is None:
        return [0.0, 0.0, 0.0]
    u = el.get("unit")
    out = []
    for a, b in (("x", "roll"), ("y", "pitch"), ("z", "yaw")):
        item = el.find(a)
        if item is None:
            item = el.find(b)
        out.append(0.0 if item is None else convert(float(item.text), u, target))
    return out
