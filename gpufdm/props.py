"""Property names as keys of P.

JSBSim's property tree treats "a/b[0]/c" and "a/b/c" as the same node, and a leading "/" names the same node as
without it (standalone JSBSim's root is the tree root). The catalog (query_property_catalog) prints index 0 without
"[0]"; P uses that spelling, and every name read from XML goes through canon() first.
"""
import re

_IDX0 = re.compile(r"\[0\](?=/|$)")


def canon(name):
    n = name.strip().lstrip("/")
    return _IDX0.sub("", n)


def indexed(name, i):
    """CreateIndexedPropertyName: name for i == 0, name[i] otherwise (canonical spelling)."""
    return name if i == 0 else f"{name}[{i}]"


def mk_property_name(name, lowercase=True):
    """FGPropertyManager::mkPropertyName: lower case, white space -> '-'."""
    return "".join(("-" if c.isspace() else (c.lower() if lowercase else c)) for c in name)
