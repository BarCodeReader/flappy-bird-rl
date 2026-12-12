"""Multi-threaded local HTTP server with HTTP 206 Byte-Range support for smooth MP4 streaming."""

from __future__ import annotations

import argparse
import os
import re
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from common.utils import WEB_DIR

RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


class RangeRequestHandler(SimpleHTTPRequestHandler):
    """Serves static files cleanly with HTTP 206 Partial Content for Safari/Chrome MP4 seeking."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        if not os.path.exists(path):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        range_header = self.headers.get("Range")
        if not range_header:
            f = open(path, "rb")
            fs = os.fstat(f.fileno())
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Content-Length", str(fs.st_size))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return f

        match = RANGE_RE.match(range_header.strip())
        if not match:
            return super().send_head()

        f = open(path, "rb")
        file_len = os.fstat(f.fileno()).st_size
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else file_len - 1
        end = min(end, file_len - 1)
        if start >= file_len or start > end:
            f.close()
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{file_len}")
            self.end_headers()
            return None

        length = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_len}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        f.seek(start)
        self._range_remaining = length
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_range_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        buf_size = 64 * 1024
        try:
            while remaining > 0:
                chunk = source.read(min(buf_size, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self._range_remaining = None

    def log_message(self, format, *args):
        return


def main() -> None:
    p = argparse.ArgumentParser(description="Serve Flappy Bird RL web dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), RangeRequestHandler)
    print(f"Serving Flappy Bird RL Dashboard at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
