"""MkDocs hooks: the research manual and the changelog enter the site from the repository root
(the only copies), and the command reference is generated from the command-line interface itself."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import click
import typer
from mkdocs.structure.files import File, Files

ROOT = Path(__file__).resolve().parents[1]
SITE_FILES = {
    "RESEARCH_MANUAL.md": "research_manual.md",
    "CHANGELOG.md": "changelog.md",
}


def _site_links(text: str) -> str:
    """Links of a root document, which are relative to the repository, as links of the site."""
    text = text.replace("](docs/", "](")
    for src, dest in SITE_FILES.items():
        text = text.replace(f"]({src}", f"]({dest}")
    return text


def _options(command: click.Command) -> list[str]:
    rows = []
    for p in command.params:
        if not isinstance(p, click.Option) or p.hidden:
            continue
        default = "" if p.default in (None, False, ()) or callable(p.default) else f"`{p.default}`"
        names = ", ".join(f"`{o}`" for o in [*p.opts, *p.secondary_opts])
        text = " ".join(str(p.help or "").split()).replace("|", "\\|")
        rows.append(f"| {names} | {default} | {text} |")
    return rows


def _command_section(path: str, command: click.Command) -> list[str]:
    out = [f"## `{path}`", "", " ".join(str(command.help or "").split()), ""]
    rows = _options(command)
    if rows:
        out += ["| Option | Default | Meaning |", "|---|---|---|", *rows, ""]
    return out


def command_reference() -> str:
    from sitewindow.workflows.cli import app

    root = typer.main.get_command(app)
    out = [
        "# Command reference",
        "",
        "Every command of `sitewindow`, generated from the command-line interface. Paths default to "
        "the data root `SITEWINDOW_DATA` (default `data`), and the result set to the tier in "
        "`SITEWINDOW_TIER` (default `full`).",
        "",
    ]

    def walk(path: str, command: click.Command) -> None:
        if isinstance(command, click.Group):
            for name in sorted(command.commands):
                walk(f"{path} {name}", command.commands[name])
        else:
            out.extend(_command_section(path, command))

    walk("sitewindow", root)
    return "\n".join(out) + "\n"


def on_files(files: Files, config: Any, **_: Any) -> Files:
    for src, dest in SITE_FILES.items():
        text = _site_links((ROOT / src).read_text())
        files.append(File.generated(config, dest, content=text))
    files.append(File.generated(config, "cli.md", content=command_reference()))
    return files


def on_page_markdown(markdown: str, page: Any, **_: Any) -> str:
    """Repository paths of root documents named in the specifications as links of the site."""
    if page.file.src_uri.startswith("specs/"):
        markdown = re.sub(r"\]\((?:\.\./)+RESEARCH_MANUAL\.md", "](../research_manual.md", markdown)
    return markdown
