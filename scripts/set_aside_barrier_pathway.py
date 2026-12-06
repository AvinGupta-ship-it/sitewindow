"""Set one pathway's records aside from a barrier table and keep them on record (manual C4, the tube
pathways of the first construction).

The rows of the pathway and its profile move from the table directory to the destination, beside
a note with the reason; the table, the profile file and the manifest hashes of the source are
rewritten without them, so that no estimate reads the set-aside records
(``barrier_sources.BARRIER_ROOTS`` does not include ``processed/superseded``).

    python scripts/set_aside_barrier_pathway.py data/processed/tier1/barriers_full.parquet \
        cnt_armchair/swcnt_5_5_x3/ortho_exterior_recomb \
        data/processed/superseded/tube_construction/tier1 --reason "..."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sitewindow.io import sha256_file


def set_aside(table: Path, pathway: str, dest: Path, reason: str) -> dict:
    stem = table.name.replace("barriers_", "").replace(".parquet", "")
    profiles_path = table.with_name(f"barrier_profiles_{stem}.json")
    manifest_path = table.with_name(f"barriers_manifest_{stem}.json")
    frame = pd.read_parquet(table)
    mine = frame["identifier"].astype(str).str.rsplit("@", n=1).str[0] == pathway
    if not mine.any():
        raise SystemExit(f"{pathway} has no record in {table}")
    profiles = json.loads(profiles_path.read_text()) if profiles_path.exists() else []
    moved_profiles = [p for p in profiles if p.get("pathway") == pathway]
    kept_profiles = [p for p in profiles if p.get("pathway") != pathway]
    dest.mkdir(parents=True, exist_ok=True)
    frame[mine].to_parquet(dest / table.name, index=False)
    (dest / profiles_path.name).write_text(json.dumps(moved_profiles, indent=1) + "\n")
    frame[~mine].to_parquet(table, index=False)
    profiles_path.write_text(json.dumps(kept_profiles, indent=1) + "\n")
    note = {
        "pathway": pathway,
        "source_table": str(table),
        "records": [str(x) for x in frame.loc[mine, "identifier"]],
        "values_eV": [float(x) for x in frame.loc[mine, "value_eV"]],
        "reason": reason,
        "files": {
            table.name: sha256_file(dest / table.name),
            profiles_path.name: sha256_file(dest / profiles_path.name),
        },
    }
    (dest / "set_aside.json").write_text(json.dumps(note, indent=1) + "\n")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["n_records"] = int((~mine).sum())
        manifest["n_pathways"] = len(kept_profiles)
        files = manifest.setdefault("files", {})
        files[table.name] = sha256_file(table)
        files[profiles_path.name] = sha256_file(profiles_path)
        manifest.setdefault("set_aside", []).append(
            {"pathway": pathway, "to": str(dest), "reason": reason}
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return note


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("table", type=Path)
    ap.add_argument("pathway")
    ap.add_argument("dest", type=Path)
    ap.add_argument("--reason", required=True)
    a = ap.parse_args()
    print(json.dumps(set_aside(a.table, a.pathway, a.dest, a.reason), indent=1))


if __name__ == "__main__":
    main()
