"""Issue #290 option A: extend patch_tree to the r48k2-era quantiser (the legacy euclid family).

The change is additive: a new family with the same six assignment edits but the legacy import
anchor (`from sklearn.cluster import KMeans`, the r48k2's model/layers.py predates the
`distances` module), a content-based family inference, and the probe entry. The euclid family and
every existing behaviour stay byte-identical.
"""
from pathlib import Path

p = Path('tools/research/stage2/anticollapse/patch_tree.py')
s = p.read_text()

s = s.replace("""FAMILIES = {family.name: family for family in (MIXED, EUCLID)}""",
'''#: The r48k2-era quantiser (issue #290): the same six assignment sites as `euclid`, but its
#: `model/layers.py` predates the `distances` module, so the import anchor is the sklearn import.
#: The historical r48k2 (2026-11-11) trained before the floor existed; every candidate of the
#: issue now carries the floor (owner decision A, VERDICT.md).
EUCLID_LEGACY = Family(
    name="euclid_legacy",
    module="model/layers.py",
    import_anchor=(
        "from sklearn.cluster import KMeans",
        "from sklearn.cluster import KMeans\\n"
        f"from {TARGET_NAME[:-3]} import (constrained_assignment, verify_assignment,\\n"
        f"                                     verify_codebook, verify_margins,\\n"
        f"                                     verify_separation)",
    ),
    edits=EUCLID.edits,
    force_edit=EUCLID.force_edit,
    layer_expr="VQLayer(8, 4)",
    extra_layer_exprs=["EMAVQLayer(8, 4)"],
)

FAMILIES = {family.name: family for family in (MIXED, EUCLID, EUCLID_LEGACY)}


def infer_family(tree: Path) -> str | None:
    """The family whose quantiser the tree actually carries.

    ``euclid`` and ``euclid_legacy`` share ``model/layers.py``; they are told apart by the
    ``distances`` import the current baseline has and the r48k2-era file does not.
    """
    tree = Path(tree)
    if (tree / "model" / "mixed_rq.py").is_file():
        return "mixed"
    module = tree / "model" / "layers.py"
    if not module.is_file():
        return None
    text = module.read_text(encoding="utf-8")
    if "from distances import build_distance" in text:
        return "euclid"
    return "euclid_legacy"''')

s = s.replace("""    if family is None:
        for name, candidate in FAMILIES.items():
            if (tree / candidate.module).is_file():
                family = name
                break
        else:
            raise UnknownTree(f"no known quantiser under {tree}")
    spec = FAMILIES[family]
    module = tree / spec.module
    if not module.is_file():
        raise UnknownTree(f"{spec.module} is missing under {tree}")""",
"""    if family is None:
        family = infer_family(tree)
        if family is None:
            raise UnknownTree(f"no known quantiser under {tree}")
    spec = FAMILIES[family]
    module = tree / spec.module
    if not module.is_file():
        raise UnknownTree(f"{spec.module} is missing under {tree}")""")

s = s.replace("""    if family is None:
        for name, candidate in FAMILIES.items():
            if (tree / candidate.module).is_file():
                family = name
                break
        else:
            raise UnknownTree(f"no known quantiser under {tree}")
    spec = FAMILIES[family]
    try:
        floor_constant(tree, family)""",
"""    if family is None:
        family = infer_family(tree)
        if family is None:
            raise UnknownTree(f"no known quantiser under {tree}")
    spec = FAMILIES[family]
    try:
        floor_constant(tree, family)""")

s = s.replace('''    "euclid": ("dim = layer.get_code_embs().shape[1]\\n"
               "x = torch.randn(4096, dim) * 0.01\\n"
               "out = layer(x)",
               "index = [value for value in out if torch.is_tensor(value)"
               " and value.dtype in (torch.int64, torch.int32) and value.numel() == 4096][-1]"),
}''',
'''    "euclid": ("dim = layer.get_code_embs().shape[1]\\n"
               "x = torch.randn(4096, dim) * 0.01\\n"
               "out = layer(x)",
               "index = [value for value in out if torch.is_tensor(value)"
               " and value.dtype in (torch.int64, torch.int32) and value.numel() == 4096][-1]"),
    "euclid_legacy": ("dim = layer.get_code_embs().shape[1]\\n"
                      "x = torch.randn(4096, dim) * 0.01\\n"
                      "out = layer(x)",
                      "index = [value for value in out if torch.is_tensor(value)"
                      " and value.dtype in (torch.int64, torch.int32) and value.numel() == 4096][-1]"),
}''')
p.write_text(s)
print('patched patch_tree')
