"""
GenRARE Africa — Lightweight HGVS notation parser.

Real HGVS validation requires the reference genome and a tool like
VariantValidator or Mutalyzer. Those add a hard external dependency we
can't justify for a hackathon-scope demo.

What this module does instead:

  • Recognises the four common notation flavours used in the atlas:
      rsID:    "rs334", "rs1050828"
      protein 3-letter HGVS:  "p.Glu6Val", "Glu6Val"
      protein 1-letter HGVS:  "p.E6V", "E6V"
      coding-DNA HGVS:        "c.20A>T", "c.235delC"
      genomic CNV:            "2.7kb Deletion", "exon 7 deletion"
  • Normalises to a canonical preferred form (3-letter HGVS for protein;
    `p.E6V` short form retained as alias).
  • Emits a parse-confidence score (`high`/`medium`/`low`) so the frontend
    can flag "we can't fully canonicalise this — consider VariantValidator".

This is a deliberately conservative parser. Its job is to expose the
limit of what we can validate locally, not to pretend to be a full
HGVS engine.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


# 3-letter → 1-letter amino acid map (HGVS standard subset)
THREE_TO_ONE = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}
ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}


@dataclass(frozen=True)
class HGVSParse:
    """The result of attempting to parse a free-form variant token."""
    raw: str
    notation_type: str        # rsid | protein_hgvs | coding_hgvs | genomic_cnv | unknown
    canonical: str            # best canonical representation we can produce
    components: dict          # parsed parts (rsid, ref_aa, position, alt_aa, ...)
    confidence: str           # high | medium | low
    explanation: str          # human-readable rationale


# ─── Patterns ──────────────────────────────────────────────────────────────

RX_RSID = re.compile(r"^\s*(rs\d+)\s*$", re.IGNORECASE)

# 3-letter protein: "Glu6Val" or "p.Glu6Val"
RX_PROT_3LET = re.compile(
    r"^\s*p?\.?\s*(?P<ref>[A-Z][a-z]{2})(?P<pos>\d+)(?P<alt>[A-Z][a-z]{2}|Ter|\*)\s*$"
)

# 1-letter protein: "E6V" or "p.E6V"
RX_PROT_1LET = re.compile(
    r"^\s*p\.\s*(?P<ref>[A-Z])(?P<pos>\d+)(?P<alt>[A-Z*])\s*$"
)

# Coding HGVS substitution: "c.20A>T" or "c.20A>T;..."
RX_CODING_SUB = re.compile(
    r"^\s*c\.(?P<pos>\d+(?:[+\-]\d+)?)(?P<ref>[ACGT])>(?P<alt>[ACGT])\s*$"
)

# Coding HGVS indel: "c.235delC", "c.100_102delGAA", "c.50dup"
RX_CODING_INDEL = re.compile(
    r"^\s*c\.(?P<pos>\d+(?:_\d+)?)(?P<op>del|dup|ins)(?P<seq>[ACGT]*)\s*$"
)

# Genomic CNV-style descriptions: "2.7kb Deletion", "exon 7 deletion", "-α3.7 deletion"
RX_GENOMIC_CNV = re.compile(
    r"deletion|duplication|exon\s*\d+", re.IGNORECASE
)


# ─── Public parser ─────────────────────────────────────────────────────────

def parse(token: str) -> HGVSParse:
    """Best-effort parse of a free-form variant token."""
    if not token:
        return HGVSParse(
            raw=token, notation_type="unknown",
            canonical="", components={}, confidence="low",
            explanation="empty input",
        )

    t = token.strip()

    # rsID
    m = RX_RSID.match(t)
    if m:
        rsid = m.group(1).lower()
        return HGVSParse(
            raw=token, notation_type="rsid",
            canonical=rsid, components={"rsid": rsid},
            confidence="high",
            explanation="dbSNP reference identifier — universally portable",
        )

    # Protein 3-letter
    m = RX_PROT_3LET.match(t)
    if m:
        ref3, pos, alt3 = m.group("ref"), int(m.group("pos")), m.group("alt")
        # Normalise stop codon variants
        ref1 = THREE_TO_ONE.get(ref3, "?")
        alt1 = THREE_TO_ONE.get(alt3, "*" if alt3 in {"Ter", "*"} else "?")
        canonical = f"p.{ref3}{pos}{alt3}"
        short = f"p.{ref1}{pos}{alt1}"
        return HGVSParse(
            raw=token, notation_type="protein_hgvs",
            canonical=canonical,
            components={
                "ref_aa_3letter": ref3,
                "ref_aa_1letter": ref1,
                "position": pos,
                "alt_aa_3letter": alt3,
                "alt_aa_1letter": alt1,
                "short_form": short,
            },
            confidence="high",
            explanation="3-letter protein-level HGVS missense — canonical form",
        )

    # Protein 1-letter
    m = RX_PROT_1LET.match(t)
    if m:
        ref1, pos, alt1 = m.group("ref"), int(m.group("pos")), m.group("alt")
        ref3 = ONE_TO_THREE.get(ref1, "?")
        alt3 = ONE_TO_THREE.get(alt1, "Ter" if alt1 == "*" else "?")
        canonical = f"p.{ref3}{pos}{alt3}"
        return HGVSParse(
            raw=token, notation_type="protein_hgvs",
            canonical=canonical,
            components={
                "ref_aa_1letter": ref1, "position": pos, "alt_aa_1letter": alt1,
                "ref_aa_3letter": ref3, "alt_aa_3letter": alt3,
                "short_form": f"p.{ref1}{pos}{alt1}",
            },
            confidence="high",
            explanation="1-letter protein-level HGVS — converted to canonical 3-letter form",
        )

    # Coding HGVS substitution
    m = RX_CODING_SUB.match(t)
    if m:
        return HGVSParse(
            raw=token, notation_type="coding_hgvs",
            canonical=f"c.{m.group('pos')}{m.group('ref')}>{m.group('alt')}",
            components={
                "position": m.group("pos"),
                "ref_nt": m.group("ref"),
                "alt_nt": m.group("alt"),
            },
            confidence="medium",
            explanation="Coding-DNA HGVS — full validation requires transcript ref (use VariantValidator)",
        )

    # Coding indel
    m = RX_CODING_INDEL.match(t)
    if m:
        return HGVSParse(
            raw=token, notation_type="coding_hgvs",
            canonical=f"c.{m.group('pos')}{m.group('op')}{m.group('seq')}",
            components={"position": m.group("pos"), "op": m.group("op"), "seq": m.group("seq")},
            confidence="medium",
            explanation="Coding-DNA indel — sequence and position need transcript context",
        )

    # Genomic CNV / loose deletion descriptions
    if RX_GENOMIC_CNV.search(t):
        return HGVSParse(
            raw=token, notation_type="genomic_cnv",
            canonical=t,
            components={"description": t},
            confidence="low",
            explanation="Free-form CNV description — not formal HGVS; needs curation",
        )

    return HGVSParse(
        raw=token, notation_type="unknown",
        canonical=t,
        components={"description": t},
        confidence="low",
        explanation="Could not parse to known HGVS notation — recommend manual review",
    )


def extract_rsid(token: str) -> Optional[str]:
    """Pull an embedded rsID from a mixed string (e.g. 'G6PD A- (rs1050828)')."""
    m = re.search(r"rs\d+", token, re.IGNORECASE)
    return m.group(0).lower() if m else None
