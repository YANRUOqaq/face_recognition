"""[成员③] 仅通过本机回环地址测试下载、校验和镜像切换。"""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import download_models as dm

SHA = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.fixture
def server(monkeypatch):
    requests = []
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            content = b"abc" if self.path == "/good/z/model" else b"bad"
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}", requests
        finally:
            http.shutdown()
            thread.join()


def test_sha256(tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"abc")
    assert dm.sha256_of(path) == SHA


@pytest.mark.parametrize("mirror,ok", [("good", True), ("bad", False)])
def test_download(server, tmp_path, mirror, ok):
    base, _ = server
    dest = tmp_path / "model.onnx"
    assert dm.download_file(f"{base}/{mirror}/z/model", dest, SHA) is ok
    assert dest.exists() is ok
    if ok:
        assert dest.read_bytes() == b"abc"
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("initial,expected", [
    (b"abc", []), (b"xyz", ["/good/z/model"]), (None, ["/bad/z/model", "/good/z/model"])
])
def test_main(server, tmp_path, monkeypatch, initial, expected):
    base, requests = server
    dest = tmp_path / "model.onnx"
    if initial is not None:
        dest.write_bytes(initial)
    monkeypatch.setattr(dm, "ensure_dirs", lambda: None)
    monkeypatch.setattr(dm, "MODELS", [dict(name="测试模型", dest=dest, sha256=SHA, path="model")])
    monkeypatch.setattr(dm, "ZOO", "z")
    mirrors = [base + "/good/"]
    if initial is None:
        mirrors.insert(0, base + "/bad/")
    monkeypatch.setattr(dm, "MIRRORS", mirrors)
    dm.main()
    assert requests == expected
    assert dm.sha256_of(dest) == SHA
    assert not list(tmp_path.glob("*.part"))
