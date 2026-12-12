from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit


def _load_visualization(
    run_dir: str | Path | None,
    model: str | None,
    images: str | Path | None,
) -> tuple[dict[str, Any], Path, str]:
    asset_root = Path(str(files("segtest").joinpath("assets", "visualizer")))
    if run_dir is None:
        data_path = asset_root / "baseline" / "visualization_data.json"
        image_root = asset_root / "baseline" / "images"
        source_label = "Built-in baseline · supplied giveaway-box data"
    else:
        if str(run_dir) == "latest":
            runs_root = Path("runs").resolve()
            run_candidates = (
                [path for path in runs_root.iterdir() if path.is_dir()]
                if runs_root.is_dir()
                else []
            )
            if not run_candidates:
                raise FileNotFoundError("No run directories were found under ./runs.")
            run_path = max(run_candidates, key=lambda path: path.stat().st_mtime)
        else:
            run_path = Path(run_dir).expanduser().resolve()
        if not run_path.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_path}")
        if model:
            candidate = run_path / model / "visualization_data.json"
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"No visualization_data.json for model {model!r} under {run_path}"
                )
            data_path = candidate
        else:
            candidates = sorted(run_path.glob("*/visualization_data.json"))
            if len(candidates) != 1:
                names = [path.parent.name for path in candidates]
                raise ValueError(
                    "Specify --model because this run does not contain exactly one "
                    f"model visualization. Found: {names}"
                )
            data_path = candidates[0]

        source_label = f"Run · {data_path.parent.name}"
        image_root_value = images
        if image_root_value is None:
            payload = json.loads(data_path.read_text(encoding="utf-8"))
            image_root_value = payload.get("image_root")
        if not image_root_value:
            raise ValueError(
                "This run does not store its source image directory. Pass --images "
                "with the RGB dataset directory."
            )
        image_root = Path(image_root_value).expanduser().resolve()

    if not data_path.is_file():
        raise FileNotFoundError(f"Visualization data not found: {data_path}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_root}")

    data = json.loads(data_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("frames"), list):
        raise ValueError(f"Unsupported visualization data format: {data_path}")
    if not data["frames"]:
        raise ValueError(f"No frames are present in {data_path}")
    return data, image_root, source_label


def serve_visualizer(
    *,
    run_dir: str | Path | None = None,
    model: str | None = None,
    images: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Serve the built-in SegTest browser visualizer for a run or sample baseline."""
    data, image_root, source_label = _load_visualization(run_dir, model, images)
    asset_root = Path(str(files("segtest").joinpath("assets", "visualizer")))
    index_path = asset_root / "index.html"
    if not index_path.is_file():
        raise FileNotFoundError(f"Packaged visualizer page is missing: {index_path}")

    image_files: dict[str, Path] = {}
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }:
            if path.name in image_files:
                raise ValueError(
                    f"Duplicate image basename {path.name!r} under {image_root}. "
                    "Place images in a directory with unique basenames or provide a "
                    "manifest-based relative path mapping."
                )
            image_files[path.name] = path

    frames = data["frames"]
    for frame in frames:
        name = Path(str(frame.get("image", ""))).name
        if not name or name not in image_files:
            raise FileNotFoundError(
                f"Source frame {frame.get('image')!r} is not present under {image_root}"
            )
        frame["image"] = name
        frame["image_url"] = "/images/" + quote(name)

    response_data = {
        **data,
        "source_label": source_label,
        "image_count": len(frames),
        "frames": frames,
    }
    response_json = json.dumps(response_data, separators=(",", ":")).encode("utf-8")
    index_bytes = index_path.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "SegTestVisualizer/1.0"

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            route = urlsplit(self.path).path
            if route in {"/", "/index.html"}:
                self._send(200, "text/html; charset=utf-8", index_bytes)
                return
            if route == "/api/visualization":
                self._send(200, "application/json; charset=utf-8", response_json)
                return
            if route.startswith("/images/"):
                name = Path(unquote(route.removeprefix("/images/"))).name
                image_path = image_files.get(name)
                if image_path is None:
                    self._send(404, "text/plain; charset=utf-8", b"Image not found")
                    return
                content_type = (
                    mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
                )
                try:
                    self._send(200, content_type, image_path.read_bytes())
                except OSError:
                    self._send(404, "text/plain; charset=utf-8", b"Image unavailable")
                return
            self._send(404, "text/plain; charset=utf-8", b"Not found")

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep the terminal output focused on startup/shutdown rather than each image.
            return

    handler = partial(Handler)
    httpd = ThreadingHTTPServer((host, int(port)), handler)
    url_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{url_host}:{httpd.server_address[1]}/"
    print(f"SegTest visualizer: {url}")
    print(f"Data source: {source_label}")
    print(f"Frames: {len(frames)} | Source images: {image_root}")
    print("Press Ctrl+C to stop.")

    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SegTest visualizer.")
    finally:
        httpd.server_close()
