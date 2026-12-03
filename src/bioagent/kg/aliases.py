"""Gene alias groups and target abbreviations that literature uses for a gene.

Alias groups are protein complexes/families that literature names as one entity. "AMPK"
is a heterotrimer (catalytic alpha1/2, beta1/2, gamma1-3); PubTator links "AMPK"
mentions to individual subunits (mostly PRKAA1), and ChEMBL models it as the protein
complex group CHEMBL2096907. "PARP" or "HDAC" name an enzyme family, and drugs are
described against the family. Queries for a group expand to every member gene.

Gene aliases are pharmacology abbreviations for a single gene whose plain text is
ambiguous in the text-mined graph: PubTator normalises "COX-2" in many abstracts to the
mitochondrial cytochrome c oxidase subunit 2 (symbol COX2, HGNC MT-CO2) rather than
prostaglandin-endoperoxide synthase 2 (PTGS2), the target of celecoxib.

Names are compared case-insensitively and ignoring punctuation and spacing, so "COX-2",
"COX 2" and "cox2" are one key.
"""

from __future__ import annotations

import re

ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "AMPK": ("PRKAA1", "PRKAA2", "PRKAB1", "PRKAB2", "PRKAG1", "PRKAG2", "PRKAG3"),
    "PI3K": ("PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "PIK3R1", "PIK3R2"),
    "MTORC1": ("MTOR", "RPTOR", "MLST8"),
    "MTORC2": ("MTOR", "RICTOR", "MLST8", "MAPKAP1"),
    "AKT": ("AKT1", "AKT2", "AKT3"),
    # Enzyme/receptor families named as one target in drug literature.
    "PARP": ("PARP1", "PARP2", "PARP3"),
    "HDAC": tuple(f"HDAC{i}" for i in range(1, 12)),
    "VEGFR": ("KDR", "FLT1", "FLT4"),
    "MEK": ("MAP2K1", "MAP2K2"),
    "ERK": ("MAPK3", "MAPK1"),
    "JAK": ("JAK1", "JAK2", "JAK3", "TYK2"),
    "CDK4/6": ("CDK4", "CDK6"),
}
_SYNONYMS: dict[str, str] = {
    "AMP-ACTIVATED PROTEIN KINASE": "AMPK",
    "AMP ACTIVATED PROTEIN KINASE": "AMPK",
    "5'-AMP-ACTIVATED PROTEIN KINASE": "AMPK",
    "PHOSPHOINOSITIDE 3-KINASE": "PI3K",
    "PHOSPHATIDYLINOSITOL 3-KINASE": "PI3K",
    "MTOR COMPLEX 1": "MTORC1",
    "MTOR COMPLEX 2": "MTORC2",
    "PKB": "AKT",
    "PROTEIN KINASE B": "AKT",
    "POLY(ADP-RIBOSE) POLYMERASE": "PARP",
    "PARPS": "PARP",
    "HISTONE DEACETYLASE": "HDAC",
    "HISTONE DEACETYLASES": "HDAC",
    "HDACS": "HDAC",
    "VEGF RECEPTOR": "VEGFR",
    "VEGF RECEPTORS": "VEGFR",
    "VEGFRS": "VEGFR",
    "MAPK/ERK KINASE": "MEK",
    "MEK1/2": "MEK",
    "ERK1/2": "ERK",
    "JANUS KINASE": "JAK",
    "JAKS": "JAK",
}
# Single-gene abbreviations -> HGNC symbol.
GENE_ALIASES: dict[str, str] = {
    "COX-2": "PTGS2",
    "CYCLOOXYGENASE-2": "PTGS2",
    "CYCLOOXYGENASE 2": "PTGS2",
    "COX-1": "PTGS1",
    "CYCLOOXYGENASE-1": "PTGS1",
    "CYCLOOXYGENASE 1": "PTGS1",
    "HER2": "ERBB2",
    "HER2/NEU": "ERBB2",
}

_PUNCT = re.compile(r"[^0-9A-Z]+")


def name_key(name: str) -> str:
    """Comparison key: upper case, punctuation and whitespace removed ("COX-2" -> "COX2")."""
    return _PUNCT.sub("", name.upper())


_GROUP_KEYS: dict[str, str] = {name_key(k): k for k in ALIAS_GROUPS} | {
    name_key(k): v for k, v in _SYNONYMS.items()
}
_GENE_KEYS: dict[str, str] = {name_key(k): v for k, v in GENE_ALIASES.items()}


def canonical_alias(name: str) -> str | None:
    """Alias group name for a complex/family name or synonym, else None."""
    return _GROUP_KEYS.get(name_key(name))


def gene_alias(name: str) -> str | None:
    """HGNC symbol for a single-gene abbreviation such as COX-2, else None."""
    return _GENE_KEYS.get(name_key(name))


def expand_gene_query(name: str) -> tuple[str | None, list[str]]:
    """Return (alias group name or None, gene symbols to match)."""
    alias = canonical_alias(name)
    if alias is not None:
        return alias, list(ALIAS_GROUPS[alias])
    symbol = gene_alias(name)
    if symbol is not None:
        return None, [symbol]
    return None, [name.strip().upper()]


def alias_groups_for(symbol: str) -> list[str]:
    s = symbol.upper()
    return [alias for alias, members in ALIAS_GROUPS.items() if s in members]
