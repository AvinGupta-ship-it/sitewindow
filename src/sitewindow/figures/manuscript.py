"""Build of the manuscript inputs (manual Sections 13 and 14): figures, tables, macros, captions
and the bibliography generated from the cached results into ``data/processed/full/figures/m<N>``,
to which ``manuscripts/m<N>/figures`` and ``tables`` are symbolic links (the verification tier
writes its own tree and leaves the links alone); a manifest records every
output with its caption and the result hashes, and the check lists every flagged macro so that no
preliminary number reaches a release."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from sitewindow import __version__
from sitewindow.figures import m1, m2, tables
from sitewindow.figures.bib import generate_bib
from sitewindow.figures.common import FIGURE_ROOT
from sitewindow.figures.macros import build_macros, check_macros, tex_name, unavailable_macros
from sitewindow.figures.status import preliminary_flags
from sitewindow.figures.tables import breakable
from sitewindow.paths import result_tier

MANUSCRIPTS = Path("manuscripts")


def _captions_tex(records: list[dict[str, Any]], path: Path) -> None:
    lines = ["% Generated captions (result hashes and tier label included); do not edit."]
    for r in records:
        camel = "".join(part[:1].upper() + part[1:] for part in r["stem"].split("_") if part)
        name = tex_name(camel)
        lines.append(f"\\newcommand{{\\cap{name}}}{{{breakable(r['caption'])}}}")
    path.write_text("\n".join(lines) + "\n")


def _link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        if link.is_dir() and not link.is_symlink():
            return
        link.unlink()
    link.symlink_to(
        os.path.relpath(target.resolve(), link.parent.resolve()), target_is_directory=True
    )


def build(manuscript: int, out_root: Path | str = FIGURE_ROOT) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = Path(out_root) / f"m{manuscript}"
    out.mkdir(parents=True, exist_ok=True)
    figs = m1.make_all(out) if manuscript == 1 else m2.make_all(out)
    tabs = tables.make_all(out / "tables") if manuscript == 1 else []
    _captions_tex([*figs, *tabs], out / "captions.tex")
    mac = build_macros(out)
    bib = generate_bib(out / "references.bib")
    if result_tier() == "full":
        m_dir = MANUSCRIPTS / f"m{manuscript}"
        _link(m_dir / "figures", out)
        if manuscript == 1:
            _link(m_dir / "tables", out / "tables")
    manifest = {
        "package_version": __version__,
        "manuscript": manuscript,
        "figures": figs,
        "tables": tabs,
        "macros": mac,
        "bibliography": bib,
        "preliminary_flags": preliminary_flags(),
        "wall_s": time.perf_counter() - t0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float))
    return manifest


def check(manuscript: int, out_root: Path | str = FIGURE_ROOT) -> list[str]:
    return check_macros(Path(out_root) / f"m{manuscript}")


def unavailable(manuscript: int, out_root: Path | str = FIGURE_ROOT) -> list[str]:
    """Macros of the text whose value is not available in the current results."""
    return unavailable_macros(Path(out_root) / f"m{manuscript}", MANUSCRIPTS / f"m{manuscript}")


def compile_pdf(manuscript: int, si: bool = False) -> subprocess.CompletedProcess:
    m_dir = MANUSCRIPTS / f"m{manuscript}"
    target = "si/main_si.tex" if si else "main.tex"
    return subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", target],
        cwd=m_dir,
        capture_output=True,
        text=True,
    )


__all__ = ["build", "check", "compile_pdf", "unavailable"]
