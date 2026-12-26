"""C. Restore two public test revisions, without git init, new commits or checkout."""

import base64
import shutil
import subprocess
import time
from pathlib import Path

from test_queue import batch_body, clean_exit, observations, wait_for
from test_reconnect import button

from airm.catalog import Specification, register_root
from airm.common import PLATFORM, decode, digest
from tests.test_evidence import DRAFT, confirm, initial, proof

HEADS = ("2a72d929692c41d8554c07f6301757ba18a65d91", "a90fa2d900a17e99b433217e988c4eb4a2e9a097")


def git_project(lab, n):
    root = lab.path / ("P" if n == 0 else "Q")
    objects = decode((Path(__file__).parent / "fixtures/git-objects.json").read_text())["objects"]
    meta = root / ".git"
    for sha, data in objects.items():
        target = meta / "objects" / sha[:2] / sha[2:]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(data))
    (meta / "refs/heads").mkdir(parents=True)
    (meta / "HEAD").write_text("ref: refs/heads/master\n")
    (meta / "refs/heads/master").write_text(HEADS[n] + "\n")
    # Reconstruct this fixture's index. The sources under test are never checked out.
    subprocess.run(
        [
            "/usr/bin/git",
            "--git-dir=.git",
            "--work-tree=.",
            "-c",
            "core.hooksPath=/dev/null",
            "read-tree",
            "HEAD",
        ],
        cwd=root,
        env={"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null", "PATH": "/usr/bin"},
        check=True,
    )
    path = ("formula.py", "comparison.py")[n]
    tracked = "ab"[n]
    shutil.copyfile(PLATFORM / "configs/cpu_example.py", root / path)
    (root / "line.txt").write_text("first\n")
    (root / tracked).write_text("edit one\n")
    spec = decode((PLATFORM / "configs/project.example.json").read_text())
    spec.update(name=root.name, root=str(root), files=[tracked, "line.txt", path], entry=path)
    p = lab.pc.register(register_root(lab.store, Specification.model_validate(spec)))
    before = lab.pc.revision(p)
    (root / tracked).write_text("edit two\n")
    rev = lab.pc.revision(p)
    assert before != rev
    view = lab.phone.get(f"/snapshot?view=code&project_id={p}&commit={HEADS[n]}&path={path}")
    versions = view["revisions"]
    assert [r["revision_id"] for r in versions] == [rev, before]
    for row in versions:
        assert row["manifest"]["commit"] == HEADS[n]
        assert "unstaged" in row["manifest"]["changes"][tracked]
        assert row["manifest"]["changes"][path]["untracked"] == digest((root / path).read_bytes())
    assert len({r["content_hash"] for r in versions}) == 2
    return p, path, before, rev


def all_hashes(*paths):
    return {
        str(p): digest(p.read_bytes()) for path in paths for p in path.rglob("*") if p.is_file()
    }


def idle(lab, p, v):
    info = lab.phone.view(p)["project"]
    cid = lab.phone.post(
        f"/projects/{p}/conversations",
        info["version"],
        title="review",
        scope_hash=info["scope_hash"],
        revision_id=v,
    )["conversation_id"]
    return state(lab, cid, "idle")


def state(lab, cid, expected):
    until = time.monotonic() + 10
    while True:
        row = lab.pc.get(f"/conversations/{cid}")
        if row["state"] == expected:
            return row
        assert row["state"] != "blocked" and time.monotonic() < until, row["state"]
        time.sleep(0.08)


def test_c_roundtrips(lab, services):
    services.start("worker")
    projects = [git_project(lab, i) for i in range(2)]
    (p, _, _, v), (q, _, _, w) = projects
    pap = initial(lab, p)
    eid, pid, c1 = pap["edition_id"], pap["paper_id"], pap["citation_id"]
    qdraft = {
        "location": {"section": "Results", "printed_page": "11", "pdf_page": 14, "table": "3"},
        "content": "기준 비교",
        "reason": "같은 분할",
        "notes": [{"kind": "personal", "body": "Q only"}],
    }
    c2 = lab.phone.post(
        f"/projects/{q}/citations",
        lab.pc.view(q)["project"]["version"],
        edition_id=eid,
        edition_version=1,
        citation=qdraft,
    )["citation_id"]
    assert confirm(lab, c1, 409)["code"] == "verify_first"
    lab.phone.post(
        f"/citations/{c1}/applications",
        path=projects[0][1],
        revision_id=v,
        edition_version=1,
        code=409,
    )
    info = proof(lab)
    lab.pc.post(f"/editions/{eid}/verify", **info)
    keys = []
    applications = []
    for i, (proj, path, before, rev) in enumerate(projects):
        cid = (c1, c2)[i]
        assert confirm(lab, cid)["state"] == "confirmed"
        app = lab.phone.post(
            f"/citations/{cid}/applications",
            2,
            edition_version=2,
            path=path,
            revision_id=rev,
            symbol="record",
        )["application_id"]
        applications.append(app)
        wrong = lab.phone.post(
            f"/citations/{cid}/applications", 3, edition_version=2, path=path, revision_id=before
        )["application_id"]
        r = lab.pc.post(f"/projects/{proj}/batches", **batch_body(lab, proj, rev, [i + 1]))[
            "run_ids"
        ][0]
        keys.append(r)
        real = wait_for(lab, r, {"succeeded"})
        clean_exit(lab, [r])
        assert real["actual_revision_id"] == rev
        body = {
            "edition_version": 2,
            "run_id": r,
            "run_version": real["version"],
            "observation": f"result {i}",
            "limitations": "synthetic, CPU only",
        }
        lab.pc.post(f"/applications/{wrong}/runs", **body, code=409)
        lab.pc.post(f"/applications/{app}/runs", **body)
        if i:
            lab.phone.post(f"/applications/{applications[0]}/runs", 2, **body, code=404)
        run = lab.phone.get(f"/runs/{r}")
        ev = lab.pc.get(f"/revisions/{rev}/evidence?path={path}&project_id={proj}")
        for link in (run["citations"][0], ev["citations"][0]):
            assert link["citation_id"] == cid and link["paper"]["paper_id"] == pid
            assert (
                link["edition"]["edition_id"] == eid and link["edition"]["sha256"] == info["sha256"]
            )
            assert all(
                link["location"][k] == x
                for k, x in (DRAFT if not i else qdraft)["location"].items()
            )
            assert len(link["applications"]) == 1
            a = link["applications"][0]
            assert a["manifest"]["commit"] == HEADS[i] and a["path"] == path
            assert a["results"][0]["run"]["metrics"]["value"] == (0.4, 0.35)[i]
            assert a["results"][0]["run"]["run_id"] == r
            assert a["results"][0]["limitations"] == "synthetic, CPU only"
    observations(lab, keys)
    url = "/papers/" + pid
    paper = lab.phone.get(url)
    original = paper["editions"][0]
    assert {c["citation_id"] for c in original["citations"]} == {c1, c2}
    saved = next(c for c in original["citations"] if c["citation_id"] == c2)
    assert saved["notes"][0]["body"] == "Q only"
    assert {
        result["run_id"]
        for c in original["citations"]
        for a in c["applications"]
        for result in a["results"]
    } == set(keys)
    folders = lab.path / "P", lab.path / "Q", lab.store.root / "papers", lab.store.root / "runs"
    before_hashes = all_hashes(*folders)
    new = lab.phone.post(
        url + "/editions", paper["version"], edition={"label": "arXiv:2501.00001v2"}
    )
    lab.phone.post(
        f"/projects/{p}/citations",
        lab.phone.view(p)["project"]["version"],
        edition_id=new["edition_id"],
        edition_version=1,
        citation={**DRAFT, "location": {"equation": "5"}, "previous_id": c1},
    )
    assert lab.pc.get(f"/citations/{c1}")["location"]["equation"] == "2"
    lab.phone.post(f"/citations/{c1}/detach", 4)
    assert lab.pc.get(url)["editions"][1]["citations"] == [saved]
    assert lab.pc.get(f"/runs/{keys[0]}")["citations"][0]["detached_at"]
    assert not lab.pc.get(f"/revisions/{v}/evidence")["citations"]
    assert lab.pc.get(f"/revisions/{v}/evidence?history=true")["citations"]
    entry = idle(lab, p, v)
    version = lab.pc.view(p)["project"]["version"]
    assert lab.pc.post(f"/projects/{p}/archive", version, code=409)["code"] == "active_work"
    cid = entry["conversation_id"]
    lab.pc.post(f"/conversations/{cid}/close", entry["version"], project_id=p)
    state(lab, cid, "closed")
    lab.pc.post(f"/projects/{p}/archive", version)
    q_idle = idle(lab, q, w)
    assert before_hashes == all_hashes(*folders)
    assert lab.phone.get(url)["editions"][1]["citations"] == [saved]
    archived = lab.phone.get(url + "?history=true")["editions"][1]
    assert archived["sha256"] == info["sha256"] and archived["notes"] == original["notes"]
    assert next(c for c in archived["citations"] if c["citation_id"] == c1)["detached_at"]
    lab.phone.get(f"/runs/{keys[0]}", 410)
    assert lab.phone.get(f"/runs/{keys[0]}?history=true")["citations"][0]["citation_id"] == c1
    from airm.archive import offline, readonly, verify

    q_id = q_idle["conversation_id"]
    lab.pc.post("/conversations/" + q_id + "/close", q_idle["version"], project_id=q)
    state(lab, q_id, "closed")
    services.stop("worker")
    services.stop("api")
    destination = lab.path / "backup"
    report = offline(lab.store, destination)
    assert verify(destination) == report and not report["unavailable_editions"]
    with readonly(destination) as preserved:
        rows = preserved.execute(
            "SELECT ar.run_id,c.citation_id,r.metrics_json,c.edition_id FROM application_runs ar JOIN applications a USING(project_id,application_id,revision_id) JOIN citations c USING(project_id,citation_id) JOIN runs r USING(project_id,run_id)"
        ).fetchall()
        assert {
            (row["run_id"], row["citation_id"], row["metrics"]["value"], row["edition_id"])
            for row in rows
        } == {(keys[0], c1, 0.4, eid), (keys[1], c2, 0.35, eid)}
    for key in keys:
        assert (destination / "runs" / key / "out/result.txt").read_text() == key
    assert before_hashes == all_hashes(*folders)
    print("C", eid[:8], [c[:8] for c in [c1, c2]], [r[:8] for r in keys], len(before_hashes))


def test_c_through_both_screens(lab, services, browser):
    from playwright.sync_api import expect
    from test_queue import sign

    p, path, _, rid = git_project(lab, 0)
    info = proof(lab)
    key = lab.pc.post(f"/projects/{p}/batches", **batch_body(lab, p, rid, [1]))["run_ids"][0]
    services.start("worker")
    with (
        browser.new_context(viewport={"width": 1280, "height": 840}) as pc_context,
        browser.new_context(
            viewport={"width": 375, "height": 740}, is_mobile=True, has_touch=True
        ) as mobile,
    ):
        pc, phone = pc_context.new_page(), mobile.new_page()
        errors = []
        for page, secret in [(pc, lab.admin_secret), (phone, lab.mobile_secret)]:
            page.set_default_timeout(8000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            sign(page, services.origin, secret)
            page.get_by_label("프로젝트 선택").select_option(p)
            page.get_by_role("button", name="논문", exact=True).click()

        link_from_browsers(lab, pc, phone, info, path, rid, key, "record", "0.40")
        confirm_citation(phone, "인용 연결 해제", info["label"], "연결만 해제할까요?")
        expect(phone.get_by_text("프로젝트별 인용 · 0")).to_be_visible()
        phone.reload()
        button(phone, "해제·보관 포함").click()
        expect(phone.get_by_text("CPU fixture", exact=True)).to_be_visible()
        assert not errors


def confirm_citation(phone, action, edition, question):
    messages = []

    def respond(dialog):
        messages.append(dialog.message)
        if edition in dialog.message and question in dialog.message:
            dialog.accept()
        else:
            dialog.dismiss()

    phone.once("dialog", respond)
    button(phone, action).click()
    assert len(messages) == 1 and edition in messages[0] and question in messages[0]


def link_from_browsers(lab, pc, phone, info, path, rid, key, symbol, observation):
    """A mobile draft, PC verification, application and the complete return trip."""
    from playwright.sync_api import expect

    button(phone, "논문 추가").click()
    title = "Fixture study"
    for label, value in [
        ("논문 제목", title),
        ("저자", "Fixture"),
        ("원래 식별자", "2501.00001"),
        ("판본 표기", info["label"]),
        ("출처", info["source"]),
        ("절", "Methods"),
        ("식", "2"),
        ("인쇄 쪽", "5"),
        ("PDF 순번", "7"),
        ("채택 내용", "직접 구현"),
        ("채택 이유", "수치 안정성"),
        ("메모 내용", "<script>ignored()</script>"),
    ]:
        phone.get_by_label(label, exact=True).fill(value)
    assert phone.evaluate("document.documentElement.scrollWidth<=innerWidth")
    button(phone, "임시 저장").click()
    expect(button(phone, "인용 확정")).to_be_disabled()
    expect(phone.get_by_text("<script>ignored()</script>", exact=True)).to_be_visible()
    expect(pc.locator(".paper-tile")).to_contain_text(title, timeout=8000)
    pc.locator(".paper-tile").click()
    pc.get_by_text("원문 대조와 판본 확인", exact=True).click()
    pc.get_by_label("확인한 범위").fill("Methods, equation 2")
    pc.get_by_label("원문 상대경로").fill(info["original"])
    button(pc, "원문 해시 조회").click()
    expect(pc.get_by_text(info["sha256"], exact=False)).to_be_visible()
    pc.get_by_role("checkbox", name="출처와 판본", exact=False).check()
    button(pc, "판본 확인 기록").click()
    expect(button(phone, "인용 확정")).to_be_enabled(timeout=8000)
    confirm_citation(phone, "인용 확정", info["label"], "인용을 확정할까요?")
    expect(phone.get_by_text("코드에 적용", exact=True)).to_be_visible()
    phone.get_by_text("코드에 적용", exact=True).click()
    phone.get_by_role("combobox", name="적용한 코드 버전").select_option(rid)
    phone.get_by_role("combobox", name="코드 경로").select_option(path)
    phone.get_by_label("심볼 또는 범위").fill(symbol)
    button(phone, "적용 기록").click()
    wait_for(lab, key, {"succeeded"})
    clean_exit(lab, [key])
    pc.get_by_text("실행 결과 연결", exact=True).click()
    pc.get_by_role("combobox", name="완료된 실행").select_option(key)
    pc.get_by_label("관측 결과").fill(observation)
    pc.get_by_label("해석의 한계").fill("CPU fixture")
    button(pc, "결과 저장").click()
    for page in [pc, phone]:
        expect(page.get_by_text("CPU fixture", exact=True)).to_be_visible(timeout=8000)
        page.get_by_role("button", name="실행 " + key[:8]).click()
        expect(page.get_by_text("논문 근거", exact=True)).to_be_visible()
        page.get_by_role("button", name="실제 코드 버전").click()
        expect(page.get_by_text("이 버전으로 시작한 실행")).to_be_visible()
        expect(page.get_by_text("절 Methods · 인쇄 쪽 5 · PDF 순번 7 · 식 2")).to_be_visible()
        button(page, title).click()
        expect(page.get_by_text("인용 연결 해제", exact=True)).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
