"""R7 and R8. No original, URL, note or instruction is sent to another service."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from airm.common import digest, uid
from airm.editions import observe_originals

INFO = {"label": "arXiv:2501.00001v1", "source": "https://fixture.invalid/1"}
DRAFT = {
    "location": {"section": "Methods", "printed_page": "5", "pdf_page": 7, "equation": "2"},
    "content": "식 구현",
    "reason": "수치 안정성",
    "notes": [
        {"kind": "personal", "body": "<script>draft()</script>"},
        {"kind": "author", "body": "Author reports improvement."},
    ],
}


def initial(lab, p, **extra):
    body = {
        "title": "The same title",
        "identifier": "2501.00001",
        "authors": "Example",
        "edition": {**INFO, "notes": [{"kind": "ai_translation", "body": "첫 번역"}]},
        "initial": {
            "project_id": p,
            "project_version": lab.pc.view(p)["project"]["version"],
            "citation": DRAFT,
        },
    }
    return lab.phone.post("/papers", lab.pc.get("/papers")["papers_version"], **(body | extra))


def proof(lab):
    path = lab.store.root / "papers" / "one.txt"
    path.write_text("eq. 2, table 3\n")
    return {
        **INFO,
        "original": "one.txt",
        "sha256": digest(path.read_bytes()),
        "checked_on": "2025-01-16",
        "scope": "식 2와 표 3",
    }


def confirm(lab, c, code=None):
    item = lab.phone.get("/citations/" + c)
    return lab.phone.post(
        f"/citations/{c}/confirm",
        item["version"],
        edition_version=item["edition"]["version"],
        review_hash=item["review_hash"],
        code=code,
    )


def test_draft_confirm_and_changed_original(lab):
    p = lab.project()
    rid = lab.pc.revision(p)
    data = initial(lab, p)
    pid, e, c = data["paper_id"], data["edition_id"], data["citation_id"]
    assert confirm(lab, c, 409)["code"] == "verify_first"
    path = f"/editions/{e}/verify"
    info = proof(lab)
    lab.phone.post(path, **info, code=403)
    lab.phone.get("/original?path=one.txt", 403)
    assert lab.pc.get("/original?path=one.txt")["sha256"] == info["sha256"]
    receipt = lab.pc.post(path, **info)
    assert receipt["state"] == "verified"
    lab.pc.post(f"/editions/{e}/notes", 2, note={"kind": "ai_summary", "body": "AI"})
    lab.phone.post(f"/citations/{c}/confirm", review_hash="wrong", edition_version=3, code=409)
    assert confirm(lab, c)["state"] == "confirmed"
    item = lab.phone.get(f"/citations/{c}")
    assert item["verified_version"] == 2
    lab.phone.post(
        f"/citations/{c}/notes", item["version"], note={"kind": "reproduction", "body": "test"}
    )
    assert len(lab.phone.get(f"/citations/{c}")["notes"]) == 3
    original = lab.store.root / "papers" / "one.txt"
    original.write_text("eq. 14")
    assert lab.pc.get("/operations/" + receipt["op_id"])["state"] == "needs_check"
    assert lab.pc.post(path, op_id=receipt["op_id"], **info)["state"] == "needs_check"
    get = f"/papers/{pid}"
    reader = lab.phone.get(get)["editions"][0]
    assert reader["state"] == "needs_check" and reader["sha256"] == info["sha256"]
    assert "original" not in reader and "original" not in reader["verifications"][0]["evidence"]
    applypath = f"/citations/{c}/applications"
    lab.phone.post(applypath, 3, edition_version=3, revision_id=rid, path="line.txt", code=409)
    observe_originals(lab.store)
    changed = lab.phone.get(get)["editions"][0]
    assert changed["version"] == 4 and changed["verifications"][-1]["reason"] == "original_changed"
    other = info | {"label": "arXiv:2501.00001v2", "sha256": digest(original.read_bytes())}
    assert lab.pc.post(path, 4, **other)["state"] == "needs_check"
    new = lab.phone.post(f"/papers/{pid}/editions", 2, edition={"label": other["label"]})[
        "edition_id"
    ]
    assert lab.pc.post(f"/editions/{new}/verify", **other)["state"] == "verified"
    old = lab.pc.get(get)["editions"][1]
    assert old["state"] == "needs_check" and old["sha256"] == info["sha256"]
    assert old["citations"][0]["location"]["equation"] == "2"
    assert [n["kind"] for n in old["notes"]] == ["ai_translation", "ai_summary"]
    assert lab.pc.post(path, 5, **info)["state"] == "needs_check"
    original.write_text("eq. 2, table 3\n")
    assert lab.pc.post(path, 6, **info)["state"] == "verified"
    lab.phone.post(applypath, 3, edition_version=7, revision_id=rid, path="line.txt", code=201)
    original.unlink()
    assert lab.pc.get(get)["editions"][1]["state"] == "needs_check"
    observe_originals(lab.store)
    assert lab.pc.get(get)["editions"][1]["version"] == 8


def test_duplicate_candidates_replay_and_rollback(lab):
    p = lab.project()
    a = initial(lab, p)
    b = initial(lab, p)
    assert a["paper_id"] != b["paper_id"]
    lib = lab.phone.get("/papers")
    assert lib["papers"][0]["candidates"] == [a["paper_id"]]
    lab.pc.post(
        "/papers",
        lib["papers_version"],
        title="must rollback",
        edition={},
        initial={"project_id": p, "project_version": 1, "citation": DRAFT},
        code=409,
    )
    assert lab.phone.get("/papers")["papers"] == lib["papers"]
    e = a["edition_id"]
    body = {"op_id": uid(), **proof(lab)}
    lab.pc.post(f"/editions/{e}/verify", **body)
    assert lab.pc.post(f"/editions/{e}/verify", **body)["version"] == 2
    c = a["citation_id"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        fs = [
            pool.submit(
                client.client.post,
                "/api/v1/citations/" + c + "/detach",
                json={"op_id": uid(), "version": 1},
            )
            for client in [lab.pc, lab.phone]
        ]
        assert sorted(f.result().status_code for f in fs) == [200, 409]
    assert lab.phone.get("/operations/" + a["op_id"])["state"] == "detached"
    assert lab.pc.get("/papers/" + a["paper_id"])["editions"][0]["citations"] == []
    assert (
        len(lab.phone.get("/papers/" + a["paper_id"] + "?history=true")["editions"][0]["citations"])
        == 1
    )
    confirm(lab, c, 410)
    lab.phone.post(f"/citations/{c}/notes", 2, note={"kind": "personal", "body": "text"}, code=410)


@pytest.mark.parametrize(
    ("label", "stage", "expected"),
    [
        ("arXiv:2501.00001", "", 422),
        ("arxiv:2501.00001v2", "", 200),
        ("10.1234/something", "", 422),
        ("10.1234/something", "print", 200),
        ("https://fixture.invalid/title", "online", 422),
    ],
)
def test_version_is_explicit(lab, label, stage, expected):
    p = lab.project()
    e = initial(lab, p, edition={})["edition_id"]
    lab.pc.post(
        f"/editions/{e}/verify",
        code=expected,
        label=label,
        stage=stage,
        source="fixture",
        checked_on="2025-11-01",
        scope="Table 3",
    )


def test_unsafe_source_and_paths(lab):
    p = lab.project()
    q = lab.project("Q")
    rid = lab.pc.revision(p)
    qid = lab.pc.revision(q)
    data = initial(lab, p)
    e, c = data["edition_id"], data["citation_id"]
    f = lab.store.root / "papers" / "link"
    f.symlink_to(lab.path / "Q" / "line.txt")
    for value in ["link", "../airm.sqlite3", "/tmp", "nested/../../tmp"]:
        lab.pc.get("/original?path=" + value, 409 if value == "link" else 422)
    lab.pc.post(f"/editions/{e}/verify", **proof(lab))
    confirm(lab, c)
    for key, path, code in [
        (qid, "line.txt", 404),
        (rid, "../line.txt", 422),
        (rid, "absent", 404),
    ]:
        lab.pc.post(
            f"/citations/{c}/applications",
            2,
            path=path,
            edition_version=2,
            revision_id=key,
            code=code,
        )
    lab.pc.get(f"/citations/{c}?project_id={q}", 404)
    lab.phone.get(f"/revisions/{rid}/evidence?project_id={q}", 404)
    assert not lab.phone.get(f"/revisions/{rid}/evidence")["citations"]
    lab.phone.post(
        f"/projects/{q}/citations",
        lab.pc.view(q)["project"]["version"],
        edition_id=e,
        edition_version=2,
        citation={**DRAFT, "previous_id": c},
        code=404,
    )
    version = lab.pc.view(p)["project"]["version"]
    lab.phone.post(
        f"/projects/{p}/citations",
        version,
        edition_id=e,
        edition_version=2,
        citation={"location": {"pdf_page": 0}},
        code=422,
    )
    empty = lab.phone.post(
        f"/projects/{p}/citations",
        version,
        edition_id=e,
        edition_version=2,
        citation={"location": {}, "previous_id": c},
    )
    assert confirm(lab, empty["citation_id"], 422)["code"] == "incomplete_citation"
