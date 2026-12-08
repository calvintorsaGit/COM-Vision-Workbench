"""Lightweight local web server for exploring TrueNAS datasets and previewing files.

Run with:
    python -m dataloader.viewer
    # Opens http://localhost:8000 automatically in your browser.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .sources import Source, make_source

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


class ViewerState:
    def __init__(self, inventory_path: str = "inventory/inventory.json") -> None:
        self.inventory_path = Path(inventory_path)
        if not self.inventory_path.exists():
            raise FileNotFoundError(
                f"{inventory_path} not found. Run 'python -m dataloader.explore nas:/mnt/<pool>/<dataset>' first."
            )
        self.data: dict[str, Any] = json.loads(self.inventory_path.read_text(encoding="utf-8"))
        self.files: list[dict] = self.data.get("files", [])
        self.dirs: list[str] = self.data.get("dirs", [])
        
        # Lazy/graceful connection: don't crash startup if NAS is unreachable or off-VPN
        self.source: Source | None = None
        self.source_error: str | None = None
        try:
            self.source = make_source(self.data.get("source", "."))
        except Exception as err:
            self.source_error = str(err)
            print(f"\n[!] WARNING: Could not connect to source ({self.data.get('source')}): {err}")
            print("[!] Viewer running in offline/metadata-only mode. Previews for remote files will be disabled.\n")

        # Index all masks using normalized relative paths (stripping 'images'/'masks' levels)
        import re
        from collections import defaultdict
        all_masks = [f for f in self.files if f.get("kind") == "image" and "mask" in f.get("path", "").lower()]

        def normalize_id(name: str) -> str:
            digits = "".join(re.findall(r"\d+", name))
            return str(int(digits)) if digits else name.rsplit(".", 1)[0].lower()

        # Build clean structural path without 'images' or 'masks' words
        def canonical_folder(folder_path: str) -> str:
            parts = [p for p in folder_path.replace("\\", "/").split("/") if p]
            cleaned = []
            for p in parts:
                p_lower = p.lower()
                if p_lower in ("images", "image", "masks", "mask", "finalimage"):
                    continue
                if p_lower.startswith("finalimagemask"):
                    continue
                cleaned.append(p)
            return "/".join(cleaned)

        def clean_mask_stem(name: str) -> str:
            s = name.rsplit(".", 1)[0].lower()
            return re.sub(r"([_-]?mask)$", "", s)

        # Store a LIST of masks per key so datasets with multiple masks (e.g. Floor and Rock) are all captured
        mask_index: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for m in all_masks:
            folder = m.get("folder", "")
            canon = canonical_folder(folder)
            norm_id = normalize_id(m.get("name", ""))
            stem = m.get("name", "").rsplit(".", 1)[0].lower()
            c_stem = clean_mask_stem(m.get("name", ""))

            for key in (folder, canon):
                mask_index[(key, stem)].append(m)
                if c_stem and c_stem != stem:
                    mask_index[(key, c_stem)].append(m)
                if norm_id:
                    mask_index[(key, norm_id)].append(m)

        # Enrich image files with Ground Truth pairing status
        paired_count = 0
        for f in self.files:
            ext = f.get("ext", "").lower()
            path_lower = f.get("path", "").lower()
            is_mask = ("mask" in path_lower) and (f.get("kind") == "image")
            is_exr = ext == ".exr"
            f["is_mask"] = is_mask
            f["is_exr"] = is_exr
            f["is_gt"] = is_mask or is_exr

            if f.get("kind") == "image":
                if is_mask:
                    f["has_groundtruth"] = False
                    f["masks"] = []
                else:
                    folder = f.get("folder", "")
                    canon = canonical_folder(folder)
                    norm_id = normalize_id(f.get("name", ""))
                    stem = f.get("name", "").rsplit(".", 1)[0].lower()

                    matched_list: list[dict] = []
                    for key in (folder, canon):
                        if (key, stem) in mask_index:
                            matched_list = mask_index[(key, stem)]
                            break
                        elif norm_id and (key, norm_id) in mask_index:
                            matched_list = mask_index[(key, norm_id)]
                            break

                    # Deduplicate matched masks by path
                    unique_masks = []
                    seen_paths = set()
                    for m in matched_list:
                        if m["path"] != f["path"] and m["path"] not in seen_paths:
                            seen_paths.add(m["path"])
                            # Add human label from folder (e.g. "Floor", "Rock_A1")
                            mask_folder_name = m.get("folder", "").rsplit("/", 1)[-1]
                            label = mask_folder_name.replace("FinalImageMask_", "").replace("FinalImageMask", "")
                            unique_masks.append({
                                "path": m["path"],
                                "name": m["name"],
                                "label": label if label else "Mask",
                                "folder": m.get("folder", ""),
                            })

                    if unique_masks:
                        f["has_groundtruth"] = True
                        f["masks"] = unique_masks
                        f["mask_path"] = unique_masks[0]["path"]
                        f["mask_name"] = unique_masks[0]["name"]
                        paired_count += 1
                    else:
                        f["has_groundtruth"] = False
                        f["masks"] = []
            else:
                f["has_groundtruth"] = False
                f["masks"] = []

        # Build complete hierarchical folder tree including top-level root datasets
        all_dirs: set[str] = set()
        for f in self.files:
            parts = f.get("rel", "").split("/")
            for i in range(1, len(parts)):
                all_dirs.add("/".join(parts[:i]))

        folders_data: list[dict] = []
        for folder in sorted(all_dirs):
            count = sum(1 for f in self.files if f.get("rel") == folder or f.get("rel", "").startswith(folder + "/"))
            # Only mark has_gt=True if this exact folder directly contains GT files (masks or .exr)
            direct_gt = sum(
                1 for f in self.files
                if "/".join(f.get("rel", "").split("/")[:-1]) == folder
                and (("mask" in f.get("path", "").lower()) or (f.get("ext", "").lower() == ".exr"))
            )
            depth = folder.count("/")
            parts = folder.split("/")
            folders_data.append({
                "folder": folder,
                "name": parts[-1],
                "parent": "/".join(parts[:-1]) if len(parts) > 1 else "",
                "depth": depth,
                "is_root": (depth == 0),
                "count": count,
                "has_gt": (direct_gt > 0),
                "direct_gt": direct_gt,
            })

        self.folders = folders_data
        self.total_size = sum(f.get("size", 0) for f in self.files)
        self.total_gt_pairs = paired_count


STATE: ViewerState | None = None


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # Suppress verbose terminal logs for smoother operation
        pass

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._serve_html()
        elif path == "/api/summary":
            self._serve_summary()
        elif path == "/api/inventory":
            self._serve_inventory()
        elif path == "/api/files":
            self._serve_files(query)
        elif path == "/api/raw":
            self._serve_raw(query)
        elif path == "/api/preview":
            self._serve_preview(query)
        elif path == "/api/diagnostics":
            self._serve_diagnostics(query)
        else:
            self.send_error(404, "Not Found")

    def _serve_html(self) -> None:
        html_path = Path(__file__).parent / "viewer_ui.html"
        if not html_path.exists():
            self.send_error(404, "viewer_ui.html not found")
            return
        content = html_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _serve_summary(self) -> None:
        assert STATE is not None
        payload = {
            "source": STATE.data.get("source"),
            "root": STATE.data.get("root"),
            "num_dirs": len(STATE.dirs),
            "num_files": len(STATE.files),
            "total_size": STATE.total_size,
            "total_gt_pairs": STATE.total_gt_pairs,
            "folders": STATE.folders,
            "source_error": STATE.source_error,
            "is_connected": STATE.source is not None,
        }
        self._send_json(payload)

    def _serve_inventory(self) -> None:
        assert STATE is not None
        payload = dict(STATE.data)
        # Use the in-memory enriched files list which has has_groundtruth, mask_path, masks, etc.
        payload["files"] = STATE.files
        self._send_json(payload)

    def _serve_diagnostics(self, query: dict[str, list[str]]) -> None:
        assert STATE is not None
        image_path = query.get("image_path", [""])[0]
        mask_path = query.get("mask_path", [""])[0]
        if not image_path:
            self.send_error(400, "Missing image_path")
            return

        try:
            from PIL import Image
            import numpy as np

            img_bytes = STATE.source.read_bytes(image_path)
            with Image.open(io.BytesIO(img_bytes)) as im:
                img_w, img_h = im.size
                img_mode = im.mode
                img_bands = len(im.getbands())

            res = {
                "image": {
                    "path": image_path,
                    "width": img_w,
                    "height": img_h,
                    "mode": img_mode,
                    "channels": img_bands,
                    "tensor_shape": [img_bands, img_h, img_w],
                },
                "has_groundtruth": False,
            }

            if mask_path:
                mask_bytes = STATE.source.read_bytes(mask_path)
                with Image.open(io.BytesIO(mask_bytes)) as m:
                    mask_w, mask_h = m.size
                    mask_mode = m.mode
                    arr = np.asarray(m)
                    non_zero = int(np.count_nonzero(arr))
                    total_px = arr.size
                    fg_pct = round((non_zero / total_px) * 100, 2) if total_px else 0.0

                res["has_groundtruth"] = True
                res["mask"] = {
                    "path": mask_path,
                    "width": mask_w,
                    "height": mask_h,
                    "mode": mask_mode,
                    "channels": len(m.getbands()),
                    "tensor_shape": [1, mask_h, mask_w],
                    "foreground_percent": fg_pct,
                    "is_empty": (fg_pct == 0.0),
                }
                res["aligned"] = (img_w == mask_w and img_h == mask_h)
                res["ready_for_training"] = res["aligned"] and not res["mask"]["is_empty"]

            self._send_json(res)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def _serve_files(self, query: dict[str, list[str]]) -> None:
        assert STATE is not None
        folder = query.get("folder", [""])[0].strip("/")
        search = query.get("search", [""])[0].lower()
        mode = query.get("mode", ["folders"])[0]
        page = max(1, int(query.get("page", ["1"])[0]))
        limit = max(1, min(100, int(query.get("limit", ["50"])[0])))

        prefix = (folder + "/") if folder else ""
        prefix_len = len(prefix)

        # 1. Discover immediate child subfolders and direct files
        subfolders_map: dict[str, dict] = {}
        direct_files: list[dict] = []
        all_subtree_files: list[dict] = []

        for f in STATE.files:
            rel = f.get("rel", "")
            if not prefix or rel.startswith(prefix):
                all_subtree_files.append(f)
                remainder = rel[prefix_len:]
                if "/" in remainder:
                    child_name = remainder.split("/")[0]
                    child_folder = (prefix + child_name).rstrip("/")
                    if child_folder not in subfolders_map:
                        subfolders_map[child_folder] = {
                            "folder": child_folder,
                            "name": child_name,
                            "count": 0,
                            "direct_gt": 0,
                            "has_gt": False,
                        }
                    subfolders_map[child_folder]["count"] += 1
                    # Only mark GT if this file is a direct child of child_folder
                    file_parent = "/".join(rel.split("/")[:-1])
                    if file_parent == child_folder:
                        if ("mask" in f.get("path", "").lower()) or (f.get("ext", "").lower() == ".exr"):
                            subfolders_map[child_folder]["direct_gt"] += 1
                else:
                    direct_files.append(f)

        for s in subfolders_map.values():
            s["has_gt"] = (s["direct_gt"] > 0)

        subfolders = sorted(
            subfolders_map.values(),
            key=lambda x: (0 if x["has_gt"] else 1, -x["count"], x["name"].lower()),
        )

        if search:
            matched = [
                f
                for f in all_subtree_files
                if search in f.get("name", "").lower() or search in f.get("rel", "").lower()
            ]
            total = len(matched)
            start = (page - 1) * limit
            self._send_json({
                "subfolders": [],
                "files": matched[start : start + limit],
                "total": total,
                "total_subtree": len(all_subtree_files),
                "page": page,
                "limit": limit,
                "mode": "search",
            })
            return

        if mode == "flat":
            total = len(all_subtree_files)
            start = (page - 1) * limit
            self._send_json({
                "subfolders": subfolders,
                "files": all_subtree_files[start : start + limit],
                "total": total,
                "total_subtree": total,
                "page": page,
                "limit": limit,
                "mode": "flat",
            })
            return

        # Default hierarchical view: show immediate child subfolders and direct files
        total = len(direct_files)
        start = (page - 1) * limit
        self._send_json({
            "subfolders": subfolders,
            "files": direct_files[start : start + limit],
            "total": total,
            "total_subtree": len(all_subtree_files),
            "page": page,
            "limit": limit,
            "mode": "folders",
        })

    def _serve_raw(self, query: dict[str, list[str]]) -> None:
        assert STATE is not None
        if STATE.source is None:
            self.send_error(503, f"TrueNAS unreachable: {STATE.source_error or 'Network timeout'}. Please check VPN.")
            return

        file_path = query.get("path", [""])[0]
        if not file_path:
            self.send_error(400, "Missing path parameter")
            return

        try:
            raw_bytes = STATE.source.read_bytes(file_path)
            ext = file_path.lower().rsplit(".", 1)[-1] if "." in file_path else ""
            content_type = "application/octet-stream"
            if ext in ("png", "jpg", "jpeg", "webp", "gif"):
                content_type = f"image/{ext if ext != 'jpg' else 'jpeg'}"

            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw_bytes)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(raw_bytes)
        except Exception as e:
            self.send_error(500, f"Error reading file: {e}")

    def _serve_preview(self, query: dict[str, list[str]]) -> None:
        assert STATE is not None
        if STATE.source is None:
            self.send_error(503, f"TrueNAS unreachable: {STATE.source_error or 'Network timeout'}. Please check VPN.")
            return

        file_path = query.get("path", [""])[0]
        if not file_path:
            self.send_error(400, "Missing path parameter")
            return

        try:
            raw_bytes = STATE.source.read_bytes(file_path)
            ext = file_path.lower().rsplit(".", 1)[-1] if "." in file_path else ""

            if ext in ("csv", "tsv"):
                text = raw_bytes.decode("utf-8", errors="replace")
                first_line = text.split("\n")[0] if text else ""
                delim = ";" if first_line.count(";") > first_line.count(",") else ("," if ext == "csv" else "\t")
                reader = csv.reader(io.StringIO(text), delimiter=delim)
                rows = [[cell.strip() for cell in r if cell != ""] for r in reader if any(r)]
                cols = rows[0] if rows else []
                data_rows = rows[1:51] if len(rows) > 1 else []
                self._send_json({"type": "table", "columns": cols, "rows": data_rows})
            elif ext in ("json", "txt", "yaml", "yml"):
                text = raw_bytes.decode("utf-8", errors="replace")
                self._send_json({"type": "text", "text": text[:10000]})
            else:
                self._send_json(
                    {
                        "type": "binary",
                        "size": len(raw_bytes),
                        "message": f"Preview not available for .{ext} file.",
                    }
                )
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

    def _send_json(self, data: Any, status: int = 200) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    global STATE
    parser = argparse.ArgumentParser(description="NAS Dataset Explorer UI")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default 8000)")
    parser.add_argument(
        "--inventory", default="inventory/inventory.json", help="Path to inventory.json"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not open browser automatically"
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    STATE = ViewerState(args.inventory)
    server_address = ("127.0.0.1", args.port)
    httpd = ThreadingHTTPServer(server_address, ViewerHandler)

    url = f"http://localhost:{args.port}"
    print(f"\n[OK] NAS Explorer running at: {url}")
    print(f"[*] Loaded {len(STATE.files):,} files across {len(STATE.dirs)} folders")
    print("Press Ctrl+C to stop the server.\n")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()


if __name__ == "__main__":
    main()
