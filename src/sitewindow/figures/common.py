"""Conventions of manual Section 13: vector PDF plus 600-dpi PNG, Okabe-Ito categorical palette,
viridis for sequential quantities, 90 % posterior bands with the median as a line, panel labels,
units in axis labels, sans-serif type at column width, and captions that carry the result hashes
and the tier label."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sitewindow import paths

OKABE_ITO = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000")
COLUMN_IN = 3.5
DOUBLE_IN = 7.2
RESULTS_ROOT = paths.processed()
FIGURE_ROOT = paths.results() / "figures"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.prop_cycle": matplotlib.cycler(color=OKABE_ITO),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 100,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "legend.frameon": False,
            "axes.grid": False,
            "lines.linewidth": 1.2,
        }
    )


def panel_label(ax, text: str) -> None:
    ax.text(
        -0.12,
        1.04,
        text,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="right",
    )


def band(ax, x, lo, hi, color, alpha: float = 0.25, label: str | None = None):
    return ax.fill_between(x, lo, hi, color=color, alpha=alpha, linewidth=0, label=label)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()[:8]


@dataclass
class Inputs:
    """The result files a figure or table reads; their short hashes enter its caption."""

    paths: list[Path] = field(default_factory=list)

    def add(self, *paths: Path | str) -> None:
        for p in paths:
            p = Path(p)
            if p.exists() and p not in self.paths:
                self.paths.append(p)

    def hashes(self) -> dict[str, str]:
        return {p.name: _sha(p) for p in self.paths}

    def label(self, max_listed: int = 10) -> str:
        """The hashes, listed in full up to ``max_listed`` files; beyond that the first files are
        listed and the rest summarized by the hash of their concatenated hashes (a caption must
        stay a bounded string)."""
        h = self.hashes()
        items = list(h.items())
        if len(items) <= max_listed:
            return "; ".join(f"{k} {v}" for k, v in items)
        rest = hashlib.sha256("".join(v for _, v in items[max_listed:]).encode()).hexdigest()[:8]
        return (
            "; ".join(f"{k} {v}" for k, v in items[:max_listed])
            + f"; and {len(items) - max_listed} further files with combined hash {rest}"
        )


def tier_label(files: list[Path]) -> str:
    """The tier of the results a caption rests on. Under the verification tier every result is a
    verification-tier one; otherwise the results of the verification directories (the barrier
    tables) are named beside the full-tier ones. Registries are inputs of every tier."""
    if paths.result_tier() == "verify":
        return paths.TIER_LABEL["verify"]
    results = [p for p in files if "registry" not in p.parts]
    tiers = {"verification tier" if "verify" in p.parts else "full tier" for p in results}
    if tiers == {"verification tier"}:
        return "verification tier"
    if tiers <= {"full tier"}:
        return "full tier"
    return "full tier with verification-tier barrier tables"


def caption(text: str, inputs: Inputs, preliminary: list[str] | None = None) -> str:
    if inputs.paths:
        parts = [
            text.strip(),
            f"Results: {tier_label(inputs.paths)}; inputs (sha256, first eight digits): {inputs.label()}.",
        ]
    else:
        parts = [
            text.strip(),
            "Analytic figure computed from the theory alone; no cached result file is read.",
        ]
    if preliminary:
        parts.append("Preliminary inputs: " + "; ".join(preliminary) + ".")
    return " ".join(parts)


def stamp(fig) -> None:
    """Mark a verification-tier figure as such on the page."""
    if paths.result_tier() == "verify":
        fig.text(
            0.995,
            0.002,
            paths.TIER_LABEL["verify"],
            ha="right",
            va="bottom",
            fontsize=6,
            color="0.4",
        )


def save(fig, stem: str, out_dir: Path, caption_text: str, kind: str = "figure") -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    stamp(fig)
    label = paths.TIER_LABEL[paths.result_tier()]
    fig.savefig(pdf, bbox_inches="tight", metadata={"Subject": label})
    fig.savefig(png, bbox_inches="tight", dpi=600, metadata={"Description": label})
    plt.close(fig)
    (out_dir / f"{stem}.caption.txt").write_text(caption_text + "\n")
    return {"stem": stem, "kind": kind, "pdf": str(pdf), "png": str(png), "caption": caption_text}


def latex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
        .replace("$", r"\$")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )


_UNICODE_TEX = (
    ("I_D/I_G", r"$I_D/I_G$"),
    ("I_D/I_D′", r"$I_D/I_{D^{\prime}}$"),
    ("√3 × √3", r"$\sqrt{3}\times\sqrt{3}$"),
    ("(√r − 1)/(√r + 1)", r"$(\sqrt{r}-1)/(\sqrt{r}+1)$"),
    ("3.1/√N", r"$3.1/\sqrt{N}$"),
    ("√N", r"$\sqrt{N}$"),
    ("√r", r"$\sqrt{r}$"),
    ("√", r"$\surd$"),
    ("⁻¹", r"$^{-1}$"),
    ("⁻²", r"$^{-2}$"),
    ("¹²C", r"$^{12}$C"),
    ("¹³C", r"$^{13}$C"),
    ("²", r"$^{2}$"),
    ("³", r"$^{3}$"),
    ("⁴", r"$^{4}$"),
    ("¹", r"$^{1}$"),
    ("⁰", r"$^{0}$"),
    ("⁵", r"$^{5}$"),
    ("₂", r"$_{2}$"),
    ("₀", r"$_{0}$"),
    ("₉₀", r"$_{90}$"),
    ("₉₉", r"$_{99}$"),
    ("ε_c", r"$\varepsilon_c$"),
    ("ε*", r"$\varepsilon^*$"),
    ("ε₂", r"$\varepsilon_2$"),
    ("ε", r"$\varepsilon$"),
    ("θ₀", r"$\theta_0$"),
    ("θ", r"$\theta$"),
    ("Δθ", r"$\Delta\theta$"),
    ("ΔD", r"$\Delta D$"),
    ("Δ", r"$\Delta$"),
    ("η_r", r"$\eta_r$"),
    ("η", r"$\eta$"),
    ("σ", r"$\sigma$"),
    ("ν", r"$\nu$"),
    ("τ", r"$\tau$"),
    ("μ", r"$\mu$"),
    ("ρ", r"$\rho$"),
    ("φ", r"$\varphi$"),
    ("χ", r"$\chi$"),
    ("δ", r"$\delta$"),
    ("π", r"$\pi$"),
    ("≥", r"$\geq$"),
    ("≤", r"$\leq$"),
    ("−", r"$-$"),
    ("×", r"$\times$"),
    ("·", r"$\cdot$"),
    ("°", r"$^{\circ}$"),
    ("½", r"$\tfrac{1}{2}$"),
    ("±", r"$\pm$"),
    ("→", r"$\rightarrow$"),
    ("≈", r"$\approx$"),
    ("Å", r"\AA{}"),
    ("–", "--"),
    ("—", "---"),
    ("’", "'"),
    ("“", "``"),
    ("”", "''"),
    ("ç", r"\c{c}"),
    ("æ", r"\ae{}"),
    ("é", r"\'e"),
    ("ü", r"\"u"),
)


def tex_text(s: str) -> str:
    """Caption or cell text as pdflatex can set it: the Unicode symbols and symbol groups of the
    generated text are replaced by tokens, the special characters are escaped, and the tokens
    become their LaTeX forms (so that the inserted LaTeX is never escaped)."""
    ordered = sorted(_UNICODE_TEX, key=lambda ab: -len(ab[0]))
    out = str(s)
    for i, (a, _) in enumerate(ordered):
        out = out.replace(a, f"\ue000{i}\ue001")
    out = latex_escape(out)
    for i, (_, b) in enumerate(ordered):
        out = out.replace(f"\ue000{i}\ue001", b)
    return out


def write_json(path: Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, default=float))


__all__ = [
    "COLUMN_IN",
    "DOUBLE_IN",
    "FIGURE_ROOT",
    "Inputs",
    "OKABE_ITO",
    "RESULTS_ROOT",
    "apply_style",
    "band",
    "caption",
    "latex_escape",
    "panel_label",
    "save",
    "stamp",
    "tex_text",
    "tier_label",
    "write_json",
]
