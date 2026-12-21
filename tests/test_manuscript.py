from hashlib import sha256
import json

import pytest

from scripts.build_manuscript import ANALYSIS, PAPER, bibliography, manuscript_files


def test_manuscript_evidence_matches_saved_figures_and_frozen_result():
    files = manuscript_files()
    evidence = json.loads(files["evidence.json"])
    assert evidence["values"]["CompletedCells"]["raw"] == 30
    assert evidence["values"]["APEffect"]["raw"] == pytest.approx(-0.09637778508813866)
    assert evidence["values"]["MatchedIncreases"]["raw"] == 0
    assert evidence["values"]["PracticalIncreases"]["raw"] == 166
    source_review = evidence["source_review"]
    assert "qu2025" in source_review["cited_keys"]
    assert "qu2025" not in source_review["unresolved"]
    assert "qu_daqfl_equations" in source_review["unresolved"]
    for name, expected in evidence["figure_hashes"].items():
        assert sha256((ANALYSIS / name).read_bytes()).hexdigest() == expected
        assert files[f"generated/{name}"] == (ANALYSIS / name).read_bytes()


def test_manuscript_bibliography_rejects_unresolved_or_unregistered_citation():
    text = PAPER.read_text(encoding="utf-8")
    for key in ("qu_daqfl_equations", "invented_reference"):
        with pytest.raises(ValueError, match="citation keys differ"):
            bibliography(text + rf"\cite{{{key}}}")
