"""Step 1: discover what folders and files exist before writing any loader.

Usage:
    python -m dataloader.explore --datasets                 # list ZFS datasets on the NAS
    python -m dataloader.explore nas:/mnt/tank/synthetic    # walk a NAS path
    python -m dataloader.explore ./synthetic_data           # walk a local folder
    python -m dataloader.explore nas:/mnt/tank --max-depth 2 --tree

Writes ``inventory/inventory.json`` + ``inventory/inventory.csv`` and prints a
summary: file types, sizes, and per-folder breakdown. The inventory is what
``dataloader.datasets`` uses to build PyTorch datasets.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .sources import Entry, make_source

# Rough modality mapping used for the summary and dataset auto-detection.
KIND_BY_EXT = {
    **dict.fromkeys([".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"], "image"),
    **dict.fromkeys([".exr", ".hdr"], "depth"),
    **dict.fromkeys([".csv", ".tsv", ".parquet", ".feather"], "table"),
    **dict.fromkeys([".npy", ".npz", ".h5", ".hdf5", ".pt", ".pth"], "array"),
    **dict.fromkeys([".json", ".jsonl", ".yaml", ".yml", ".xml", ".txt"], "annotation"),
    **dict.fromkeys([".fits", ".fit", ".fts"], "fits"),
    **dict.fromkeys([".zip", ".tar", ".gz", ".tgz", ".7z"], "archive"),
}


def kind_of(name: str) -> str:
    suffixes = PurePosixPath(name.lower()).suffixes
    if suffixes[-2:] == [".tar", ".gz"]:
        return "archive"
    return KIND_BY_EXT.get(suffixes[-1] if suffixes else "", "other")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} PB"


def build_inventory(spec: str, max_depth: int | None, tree: bool) -> dict:
    source = make_source(spec)
    files: list[dict] = []
    dirs: list[str] = []
    for e in source.walk(max_depth=max_depth):
        if tree:
            print(f"{'  ' * e.depth}{'[D] ' if e.is_dir else '    '}{e.name}"
                  f"{'' if e.is_dir else f'  ({human(e.size)})'}")
        if e.is_dir:
            dirs.append(e.path)
        else:
            files.append(_file_row(e, source.root))
        if len(files) and len(files) % 1000 == 0:
            print(f"  ... {len(files):,} files scanned")
    return {
        "source": spec,
        "root": source.root,
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "max_depth": max_depth,
        "num_dirs": len(dirs),
        "num_files": len(files),
        "dirs": dirs,
        "files": files,
    }


def _file_row(e: Entry, root: str) -> dict:
    rel = PurePosixPath(e.path).relative_to(PurePosixPath(root)).as_posix()
    p = PurePosixPath(rel)
    return {
        "path": e.path,
        "rel": rel,
        "folder": p.parent.as_posix(),
        "name": e.name,
        "ext": p.suffix.lower(),
        "kind": kind_of(e.name),
        "size": e.size,
    }


def print_summary(inv: dict) -> None:
    files = inv["files"]
    total = sum(f["size"] for f in files)
    print(f"\n=== {inv['source']} ===")
    print(f"{inv['num_dirs']:,} folders, {inv['num_files']:,} files, {human(total)}\n")

    print("By kind / extension:")
    by_ext: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for f in files:
        by_ext[(f["kind"], f["ext"] or "(none)")][0] += 1
        by_ext[(f["kind"], f["ext"] or "(none)")][1] += f["size"]
    for (kind, ext), (n, size) in sorted(by_ext.items(), key=lambda kv: -kv[1][0]):
        print(f"  {kind:<11} {ext:<10} {n:>8,} files  {human(size):>12}")

    print("\nTop folders (by file count):")
    by_folder: dict[str, Counter] = defaultdict(Counter)
    for f in files:
        by_folder[f["folder"]][f["kind"]] += 1
    for folder, kinds in sorted(by_folder.items(), key=lambda kv: -sum(kv[1].values()))[:25]:
        mix = ", ".join(f"{k}:{n}" for k, n in kinds.most_common())
        print(f"  {folder:<50} {sum(kinds.values()):>7,}  [{mix}]")


def save(inv: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    with open(out_dir / "inventory.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "rel", "folder", "name", "ext", "kind", "size"])
        w.writeheader()
        w.writerows(inv["files"])
    print(f"\nSaved {out_dir / 'inventory.json'} and {out_dir / 'inventory.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="local path or nas:/mnt/<pool>/<path>")
    ap.add_argument("--datasets", action="store_true", help="list ZFS datasets on the NAS")
    ap.add_argument("--max-depth", type=int, default=None)
    ap.add_argument("--tree", action="store_true", help="print a tree while scanning")
    ap.add_argument("--out", default="inventory", help="output folder")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if args.datasets:
        from .truenas_client import TrueNASClient
        with TrueNASClient() as c:
            print(f"Connected via {c.transport}\n")
            for ds in c.datasets():
                print(f"  {ds['name']:<45} {ds['mountpoint'] or '-':<45} {ds['used'] or ''}")
        print("\nNext: python -m dataloader.explore nas:<mountpoint> --max-depth 2 --tree")
        return

    if not args.source:
        ap.error("give a source path, or use --datasets")
    inv = build_inventory(args.source, args.max_depth, args.tree)
    print_summary(inv)
    save(inv, Path(args.out))


if __name__ == "__main__":
    main()
