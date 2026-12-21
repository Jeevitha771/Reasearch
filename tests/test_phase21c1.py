from pathlib import Path

import pytest

from scripts import build_phase21c1 as build


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    output = tmp_path / "paper"
    output.mkdir()
    (output / "generated").mkdir()
    (output / "generated/references.bib").write_text("bibliography")
    (output / "paper.tex").write_text("source")
    (output / "paper.pdf").write_bytes(b"%PDF-1.5 test")
    (output / "paper.log").write_text("clean")
    source = tmp_path / "input.csv"
    source.write_text("x,y")
    monkeypatch.setattr(build, "OUTPUT", output)
    monkeypatch.setattr(build, "INPUTS", {"fixture": source})
    return output


def test_manifest_records_post_compile_files_and_detects_changes(bundle):
    build.finalize()
    manifest = build.verify()
    assert manifest["outputs"]["paper.pdf"] == build.file_record(bundle / "paper.pdf")
    (bundle / "paper.log").write_text("changed")
    with pytest.raises(ValueError, match="Manifest differs"):
        build.verify()


@pytest.mark.parametrize("warning", [
    r"Overfull \hbox (1pt too wide)",
    "LaTeX Warning: Reference `foo' undefined",
    "There were undefined citations",
    "Missing character: There is no glyph",
])
def test_finalize_rejects_bad_log(bundle, warning):
    (bundle / "paper.log").write_text(warning)
    with pytest.raises(ValueError, match="TeX log"):
        build.finalize()


def test_finalize_requires_real_pdf(bundle):
    (bundle / "paper.pdf").write_bytes(b"not a PDF")
    with pytest.raises(ValueError, match="PDF header"):
        build.finalize()


def test_manifest_records_generator_and_environment(bundle):
    build.finalize()
    inputs = build.verify()["inputs"]
    for name in ("scripts/build_phase21c1.py", "pyproject.toml", "uv.lock", ".python-version", "README.md"):
        record = next(r for r in inputs.values() if r["path"] == name)
        assert {key: record[key] for key in ("sha256", "bytes")} == build.file_record(Path(name))
