"""Tests for the local pair review tool. They use a blank copy of the form."""

import csv
import http.client
import json
import re
import subprocess
import sys
import threading

import pytest

from src.data.common import ROOT
from src.data.review_pairs import CHOICES, make_server


@pytest.fixture
def tool(cfg, tmp_path):
    """Run the tool on a blank copy and yield (request function, copy path)."""
    original = ROOT / cfg["paths"]["pair_review"]
    before = original.read_bytes()
    copy = tmp_path / "pair_review.csv"
    ids = [line.split(",")[0] for line in before.decode("utf-8-sig").splitlines()[1:]]
    copy.write_text("pair_id,decision,note\n" + "".join(f"{i},,\n" for i in ids))
    server = make_server(copy, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        payload = None if body is None else json.dumps(body)
        connection.request(method, path, payload, headers or {})
        response = connection.getresponse()
        return response.status, response.headers, response.read()

    yield request, copy
    server.shutdown()
    server.server_close()
    assert original.read_bytes() == before


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_each_choice_is_saved_and_nothing_else_changes(tool):
    request, copy = tool
    before = rows(copy)
    for row, (choice, (decision, note)) in zip(before, CHOICES.items()):
        body = {"pair_id": row["pair_id"], "choice": choice}
        assert request("POST", "/api/answer", body)[0] == 200
        row.update(decision=decision, note=note)
    assert rows(copy) == before
    assert json.loads(request("GET", "/api/pairs")[2]) == before
    assert [p.name for p in copy.parent.iterdir()] == ["pair_review.csv"]


def test_answer_can_be_changed(tool):
    request, copy = tool
    pair_id = rows(copy)[0]["pair_id"]
    for choice in ("copy", "different"):
        request("POST", "/api/answer", {"pair_id": pair_id, "choice": choice})
    assert rows(copy)[0] == {"pair_id": pair_id, "decision": "different", "note": ""}


def test_nothing_identifying_reaches_the_browser(tool):
    request, copy = tool
    secret = re.compile(rb"benign|malignant|normal|cosine|hash_distance|busi|image_id", re.I)
    for path in ("/", "/api/pairs"):
        assert not secret.search(request("GET", path)[2])
    for row in rows(copy):
        for side in ("left", "right"):
            status, headers, body = request("GET", f"/image/{row['pair_id']}/{side}")
            assert status == 200 and body.startswith(b"\x89PNG")
            assert not secret.search(str(headers).encode())
            assert not re.search(rb"tEXt|iTXt|zTXt|benign|malignant", body)


def test_invalid_and_foreign_requests_are_rejected(tool):
    request, copy = tool
    before = copy.read_bytes()
    good = {"pair_id": rows(copy)[0]["pair_id"], "choice": "copy"}
    assert request("POST", "/api/answer", {**good, "choice": "maybe"})[0] == 400
    assert request("POST", "/api/answer", {**good, "pair_id": "P0001"})[0] == 400
    assert request("POST", "/api/answer", good, {"Origin": "http://example.com"})[0] == 403
    assert request("GET", "/api/pairs", headers={"Host": "example.com"})[0] == 403
    assert request("GET", "/../CLAUDE.md")[0] == 404
    assert copy.read_bytes() == before


def test_only_standard_library_is_used():
    code = (
        "import sys, src.data.review_pairs; "
        "print([m for m in sys.modules if m.split('.')[0] in ('yaml', 'numpy', 'pandas', 'PIL')])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_only_listed_pairs_are_shown_in_list_order(cfg, tmp_path):
    original = (ROOT / cfg["paths"]["pair_review"]).read_text(encoding="utf-8-sig")
    ids = [line.split(",")[0] for line in original.splitlines()[1:]]
    copy = tmp_path / "pair_review.csv"
    copy.write_text("pair_id,decision,note\n" + "".join(f"{i},,\n" for i in ids))
    chosen = [ids[7], ids[2], ids[5]]
    server = make_server(copy, 0, chosen)
    server.server_close()
    assert [r["pair_id"] for r in server.store.shown_rows()] == chosen
    assert set(server.store.images) == set(chosen)
    server.store.answer(ids[2], "lesion")
    saved = {r["pair_id"]: r["decision"] for r in rows(copy)}
    assert len(saved) == len(ids) and [i for i in ids if saved[i]] == [ids[2]]
    with pytest.raises(ValueError):
        make_server(copy, 0, [ids[0], ids[0]])
