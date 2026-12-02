"""Report wording, composed directly from the measured facts of the case (no language model, works fully offline and instantly).

    narrative = build_narrative(assessment)

Sections have distinct purposes: Findings = observations, Impression = hedged interpretation (classification and localisation judged separately),
Conclusion = advice and limits (no numbers). Classification confidence and localisation reliability never colour each other.
Nothing the system does not measure (side, lobe, size in mm, enhancement, oedema, grade ...) is ever stated, and nothing reads as a diagnosis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.inference.assessment import NAMES, NOUN, Assessment, pct

SMOOTH, LOBULATED = 0.93, 0.85          # outline wording by solidity of the marked area (wording only)


@dataclass
class Narrative:
    findings: list = field(default_factory=list)
    impression: list = field(default_factory=list)
    conclusion: list = field(default_factory=list)
    analysis: list = field(default_factory=list)      # explanation of Figures 1, 2 and 3
    notes: list = field(default_factory=list)         # unused; kept for compatibility
    source: str = "standard"


def outline_word(a: Assessment) -> str | None:
    if a.solidity is None:
        return None
    return "smooth" if a.solidity >= SMOOTH else "lobulated" if a.solidity >= LOBULATED else "irregular"


def hedge(a: Assessment) -> str:
    return "may represent" if a.class_low else "is suggestive of" if a.class_level == "moderate" else "is consistent with"


def compose(a: Assessment) -> Narrative:
    """The complete report wording for one case."""
    conf, n = pct(a.confidence), Narrative()
    if a.tumour:
        noun = NOUN[a.label]
        if a.seg_state == "marked":
            outline = outline_word(a)
            n.findings = [f"{'A focal abnormal area is' if a.parts <= 1 else 'An abnormal area comprising ' + str(a.parts) + ' separate parts is'} marked on the slice reviewed (Figure 3).",
                          f"The marked region occupies approximately {100 * a.area_fraction:.1f}% of the slice and has {'an' if outline[0] in 'aeiou' else 'a'} {outline} outline.",
                          f"The mean localisation probability within the marked region is {pct(a.seg_certainty)}."]
            second = f"The localisation is of {a.seg_level} reliability."
        else:
            n.findings = ["An abnormal pattern is suggested on the slice reviewed, but no distinct region could be marked (Figure 3).",
                          f"The likelihood map shows a peak probability of {pct(a.peak)}."]
            second = "The localisation is inconclusive."
        first = f"The appearance {hedge(a)} {noun}; the classification confidence is {conf}" + (", which is low; interpret with caution." if a.class_low else f" ({a.class_level}).")
        n.impression = [first, second]
        n.conclusion = ["Review of the complete MRI study with clinical correlation by a radiologist is advised, and a specialist opinion may be considered. "
                        "This assessment covers a single slice and only glioma, meningioma and pituitary tumour."
                        + (" Radiologist review is essential because part of this result is below the reliability threshold." if a.class_low or a.seg_low or a.seg_state == "no_region" else "")]
        fig3 = (f"Figure 3 shows the localisation: the green line and shaded area mark the region, about {100 * a.area_fraction:.1f}% of the slice. The mean localisation probability, "
                f"{pct(a.seg_certainty)}, is the average predicted probability of tumour within it." if a.seg_state == "marked" else
                f"Figure 3 is a likelihood map from dark (unlikely) to bright yellow (very likely), with a peak of {pct(a.peak)}; no region reached the threshold for marking.")
    else:
        n.findings = ["No tumour pattern is identified on the slice reviewed; no region was marked.",
                      "No focal abnormal area suggestive of glioma, meningioma or pituitary tumour is seen."]
        n.impression = [f"No tumour; the classification confidence is {conf}" + (", which is low, and a tumour cannot be confidently excluded." if a.class_low else f" ({a.class_level}).")]
        n.conclusion = ["Clinical correlation is recommended and review by a radiologist is advised"
                        + (", and is essential here because the confidence is low" if a.class_low else ", with further evaluation if symptoms persist")
                        + ". This assessment covers a single slice only."]
        fig3 = "Figure 3 is not applicable: no tumour was identified, so no localisation was performed."
    n.analysis = ["Figure 1 shows the input MRI slice as submitted, resized to 512 x 512 pixels.",
                  f"Figure 2 is the classification heatmap (Grad-CAM) for {NAMES[a.label]} with a confidence of {conf}. Colours indicate influence on the classification: red and yellow the greatest, "
                  "green intermediate and blue the least. It shows which regions influenced the classification and does not delineate the tumour.",
                  fig3]
    return n


def build_narrative(a: Assessment) -> Narrative:
    return compose(a)
