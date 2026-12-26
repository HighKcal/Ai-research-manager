"""Append-only provenance across editions, projects, exact code snapshots and actual runs."""

from pathlib import Path

from fastapi import APIRouter
from pydantic import Field

from . import editions
from .access import Api, Business, Id, Write
from .catalog import Input, project
from .common import Problem, Record, encode, fingerprint, now, require, uid
from .db import DB, all_rows, control, event, expect, one
from .files import relative
from .jobs import TERMINAL, run_row
from .results import summary

router = APIRouter()
router.include_router(editions.router)


class Location(Input):
    section: str = Field(default="", max_length=300)
    printed_page: str = Field(default="", max_length=64)
    pdf_page: int | None = Field(default=None, ge=1, le=10**6)
    equation: str = Field(default="", max_length=128)
    figure: str = Field(default="", max_length=128)
    table: str = Field(default="", max_length=128)


class Draft(Input):
    location: Location
    content: str = Field(default="", max_length=4000)
    reason: str = Field(default="", max_length=4000)
    previous_id: Id | None = None
    notes: list[editions.Note] = Field(default_factory=list, max_length=20)


class Initial(Input):
    project_id: Id
    project_version: int
    citation: Draft


class CreatePaper(Write):
    title: str = Field(min_length=1, max_length=500)
    authors: str = Field(default="", max_length=2000)
    identifier: str = Field(default="", max_length=300)
    edition: editions.Edition | None = None
    initial: Initial | None = None


class Cite(Write):
    edition_id: Id
    edition_version: int
    citation: Draft


class Confirm(Write):
    edition_version: int
    review_hash: str


class Apply(Write):
    edition_version: int
    revision_id: Id
    path: str
    symbol: str = Field(default="", max_length=300)


class Link(Write):
    edition_version: int
    run_id: Id
    run_version: int
    observation: str = Field(min_length=1, max_length=4000)
    limitations: str = Field(min_length=1, max_length=4000)


class AppendNote(Write):
    note: editions.Note


def citation(db: DB, key: str) -> Record:
    return one(db, "SELECT * FROM citations WHERE citation_id=?", key)


def active(db: DB, key: str, version: int | None = None) -> Record:
    c = citation(db, key)
    project(db, c["project_id"])
    if version is not None:
        expect(c, version)
    require(c["detached_at"] is None, "detached", 410)
    return c


def change(db: DB, c: Record) -> Record:
    db.execute("UPDATE citations SET version=version+1 WHERE citation_id=?", (c["citation_id"],))
    event(db, "evidence", c["citation_id"], c["version"] + 1, c["project_id"])
    return receipt(citation(db, c["citation_id"]))


def receipt(c: Record) -> Record:
    return {
        "kind": "citation",
        "citation_id": c["citation_id"],
        "edition_id": c["edition_id"],
        "project_id": c["project_id"],
        "state": "detached" if c["detached_at"] else c["state"],
        "version": c["version"],
    }


def draft(
    db: DB, device: str, project_id: str, version: int, edition_id: str, data: Draft
) -> Record:
    expect(project(db, project_id), version)
    if data.previous_id:
        prev = citation(db, data.previous_id)
        require(prev["project_id"] == project_id, "not_found", 404)
    key = uid()
    db.execute(
        "INSERT INTO citations(citation_id,project_id,edition_id,previous_id,location_json,content,reason,created_at) VALUES(?,?,?,?,?,?,?,?)",
        (
            key,
            project_id,
            edition_id,
            data.previous_id,
            encode(data.location.model_dump()),
            data.content,
            data.reason,
            now(),
        ),
    )
    editions.add_notes(db, device, data.notes, citation=key)
    db.execute("UPDATE projects SET version=version+1 WHERE project_id=?", (project_id,))
    event(db, "project", project_id, version + 1, project_id)
    event(db, "evidence", key, 1, project_id)
    return receipt(citation(db, key))


@router.post("/papers")
def create(body: CreatePaper, api: Api):
    def commit(db: DB, a: Record):
        expect(control(db), body.version, "papers_version")
        key = uid()
        db.execute(
            "INSERT INTO papers(paper_id,title,authors,identifier,created_at) VALUES(?,?,?,?,?)",
            (key, body.title, body.authors, body.identifier, now()),
        )
        db.execute("UPDATE control SET papers_version=papers_version+1")
        event(db, "evidence", key, 1)
        if body.edition:
            result = editions.add_edition(db, a, editions.paper(db, key), body.edition)
            if body.initial:
                d = body.initial
                return {
                    **draft(
                        db,
                        a["device_id"],
                        d.project_id,
                        d.project_version,
                        result["edition_id"],
                        d.citation,
                    ),
                    "paper_id": key,
                }
            return result
        require(not body.initial, "edition_required")
        return {"kind": "paper", "paper_id": key, "state": "recorded", "version": 1}

    return api.write(body, commit, status=201)


@router.post("/projects/{key}/citations")
def create_citation(key: str, body: Cite, api: Api):
    def commit(db: DB, a: Record):
        expect(editions.edition(db, body.edition_id), body.edition_version)
        return draft(db, a["device_id"], key, body.version, body.edition_id, body.citation)

    return api.write(body, commit, status=201)


def review(c: Record, e: Record) -> str:
    return fingerprint(
        [
            c["citation_id"],
            c["project_id"],
            c["location"],
            c["reason"],
            c["content"],
            e["edition_id"],
            e["version"],
            e["label"],
            e["scope"],
            e["source"],
            e["sha256"],
        ]
    )


@router.post("/citations/{key}/confirm")
def confirm(key: str, body: Confirm, api: Api):
    def commit(db: DB, a: Record):
        c = active(db, key, body.version)
        e = editions.verified(api.store.root, db, c["edition_id"], body.edition_version)
        require(c["state"] == "draft", "already_confirmed", 409)
        require(c["content"] and c["reason"] and any(c["location"].values()), "incomplete_citation")
        require(review(c, e) == body.review_hash, "scope_changed", 409)
        db.execute(
            "UPDATE citations SET state='confirmed',confirmed_by=?,confirmed_at=?,verified_version=(SELECT max(edition_version) FROM verifications WHERE edition_id=? AND state='verified') WHERE citation_id=?",
            (a["device_id"], now(), e["edition_id"], key),
        )
        return change(db, c)

    return api.write(body, commit)


@router.post("/citations/{key}/detach")
def detach(key: str, body: Write, api: Api):
    def commit(db: DB, a: Record):
        c = active(db, key, body.version)
        db.execute("UPDATE citations SET detached_at=? WHERE citation_id=?", (now(), key))
        return change(db, c)

    return api.write(body, commit)


@router.post("/citations/{key}/notes")
def citation_note(key: str, body: AppendNote, api: Business):
    def commit(db: DB, a: Record):
        c = active(db, key, body.version)
        editions.add_notes(db, a["device_id"], [body.note], citation=key)
        return change(db, c)

    return api.write(body, commit, status=201)


@router.post("/editions/{key}/notes")
def edition_note(key: str, body: AppendNote, api: Api):
    def commit(db: DB, a: Record):
        e = editions.edition(db, key)
        expect(e, body.version)
        editions.add_notes(db, a["device_id"], [body.note], edition=key)
        db.execute("UPDATE editions SET version=version+1 WHERE edition_id=?", (key,))
        event(db, "evidence", key, e["version"] + 1)
        return {
            "kind": "edition",
            "version": e["version"] + 1,
            "state": e["state"],
            "edition_id": key,
        }

    return api.write(body, commit, status=201)


def usable(root: Path, db: DB, c: Record, version: int):
    require(c["state"] == "confirmed", "confirm_first", 409)
    editions.verified(root, db, c["edition_id"], version)


def application(db: DB, key: str) -> Record:
    return one(db, "SELECT * FROM applications WHERE application_id=?", key)


@router.post("/citations/{key}/applications")
def apply_code(key: str, body: Apply, api: Api):
    def commit(db: DB, a: Record):
        c = active(db, key, body.version)
        pid = c["project_id"]
        usable(api.store.root, db, c, body.edition_version)
        rev = one(
            db,
            "SELECT * FROM revisions WHERE project_id=? AND revision_id=?",
            pid,
            body.revision_id,
        )
        require("code/" + relative(body.path) in rev["manifest"]["files"], "not_found", 404)
        require(
            not db.execute(
                "SELECT 1 FROM applications WHERE citation_id=? AND revision_id=? AND path=? AND symbol=?",
                (key, body.revision_id, body.path, body.symbol),
            ).fetchone(),
            "already_applied",
            409,
        )
        aid = uid()
        db.execute(
            "INSERT INTO applications(application_id,project_id,citation_id,revision_id,path,symbol,created_at) VALUES(?,?,?,?,?,?,?)",
            (aid, pid, key, body.revision_id, body.path, body.symbol, now()),
        )
        change(db, c)
        event(db, "evidence", aid, 1, pid)
        return {
            "kind": "application",
            "project_id": pid,
            "citation_id": key,
            "application_id": aid,
            "state": "applied",
            "version": 1,
        }

    return api.write(body, commit, status=201)


@router.post("/applications/{key}/runs")
def record_result(key: str, body: Link, api: Api):
    def commit(db: DB, a: Record):
        link = application(db, key)
        expect(link, body.version)
        c = active(db, link["citation_id"])
        usable(api.store.root, db, c, body.edition_version)
        from .jobs import is_probe

        r = run_row(db, body.run_id)
        require(r["project_id"] == link["project_id"], "not_found", 404)
        require(not is_probe(db, body.run_id), "gpu_probe_result", 409)
        expect(r, body.run_version)
        require(
            r["state"] in TERMINAL
            and r["started_at"]
            and r["actual_revision_id"] == link["revision_id"],
            "actual_code_required",
            409,
        )
        require(
            not db.execute(
                "SELECT 1 FROM application_runs WHERE application_id=? AND run_id=?",
                (key, body.run_id),
            ).fetchone(),
            "already_linked",
            409,
        )
        rid = uid()
        db.execute(
            "INSERT INTO application_runs VALUES(?,?,?,?,?,?,?,?)",
            (
                rid,
                link["project_id"],
                key,
                link["revision_id"],
                body.run_id,
                body.observation,
                body.limitations,
                now(),
            ),
        )
        db.execute("UPDATE applications SET version=version+1 WHERE application_id=?", (key,))
        event(db, "evidence", key, body.version + 1, link["project_id"])
        event(db, "evidence", rid, 1, link["project_id"])
        return {
            "kind": "application",
            "project_id": link["project_id"],
            "application_id": key,
            "result_id": rid,
            "run_id": body.run_id,
            "state": "linked",
            "version": body.version + 1,
        }

    return api.write(body, commit, status=201)


def projection(
    db: DB,
    root: Path,
    c: Record,
    *,
    revision: str | None = None,
    path: str | None = None,
    run: str | None = None,
) -> Record:
    e = editions.public_edition(db, root, editions.edition(db, c["edition_id"]), False)
    p = editions.paper(db, e["paper_id"])
    apps = all_rows(
        db,
        "SELECT a.*,v.content_hash,v.manifest_json FROM applications a "
        "JOIN revisions v USING(project_id,revision_id) WHERE a.citation_id=? "
        "AND (? IS NULL OR a.revision_id=?) AND (? IS NULL OR a.path=?) "
        "AND (? IS NULL OR EXISTS(SELECT 1 FROM application_runs ar WHERE ar.application_id=a.application_id AND ar.run_id=?)) ORDER BY a.rowid",
        c["citation_id"],
        revision,
        revision,
        path,
        path,
        run,
        run,
    )
    for app in apps:
        results = all_rows(
            db,
            "SELECT * FROM application_runs WHERE application_id=? "
            "AND (? IS NULL OR run_id=?) ORDER BY rowid",
            app["application_id"],
            run,
            run,
        )
        for r in results:
            r["run"] = summary(run_row(db, r["run_id"]))
        app["results"] = results
    previous = one(db, "SELECT name,state FROM projects WHERE project_id=?", c["project_id"])
    return {
        **c,
        "edition": e,
        "paper": {key: p[key] for key in ("paper_id", "title", "authors", "identifier")},
        "applications": apps,
        "review_hash": review(c, e),
        "project_name": previous["name"],
        "project_state": previous["state"],
        "notes": editions.notes(db, "citation", c["citation_id"]),
    }


def for_run(db: DB, root: Path, key: str) -> list[Record]:
    rows = all_rows(
        db,
        "SELECT DISTINCT c.* FROM citations c JOIN applications a USING(project_id,citation_id)"
        " JOIN application_runs ar USING(project_id,application_id,revision_id) WHERE ar.run_id=?",
        key,
    )
    return [projection(db, root, c, run=key) for c in rows]


def for_project(db: DB, root: Path, key: str, history: bool) -> list[Record]:
    rows = all_rows(
        db,
        "SELECT * FROM citations WHERE project_id=? AND (? OR detached_at IS NULL) ORDER BY rowid DESC",
        key,
        history,
    )
    return [projection(db, root, c) for c in rows]


@router.get("/papers/{key}")
def paper_detail(key: str, api: Api, history: bool = False):
    def read(db: DB, a: Record):
        row = editions.paper(db, key)
        items = []
        for e in all_rows(db, "SELECT * FROM editions WHERE paper_id=? ORDER BY rowid DESC", key):
            item = editions.public_edition(db, api.store.root, e, a["role"] == "admin", True)
            item["citations"] = []
            for c in all_rows(
                db,
                "SELECT * FROM citations WHERE edition_id=? AND (? OR detached_at IS NULL) ORDER BY rowid DESC",
                e["edition_id"],
                history,
            ):
                try:
                    project(db, c["project_id"], history=history)
                except Problem as exc:
                    if exc.status in (409, 410):
                        continue
                    raise
                item["citations"].append(projection(db, api.store.root, c))
            items.append(item)
        return {**row, "editions": items}

    return api.read(read)


@router.get("/citations/{key}")
def citation_detail(key: str, api: Api, project_id: str | None = None, history: bool = False):
    def read(db: DB, a: Record):
        c = citation(db, key)
        require(not project_id or c["project_id"] == project_id, "not_found", 404)
        project(db, c["project_id"], history=history)
        return projection(db, api.store.root, c)

    return api.read(read)


@router.get("/revisions/{key}/evidence")
def revision_evidence(
    key: str,
    api: Api,
    project_id: str | None = None,
    path: str | None = None,
    history: bool = False,
):
    def read(db: DB, a: Record):
        r = one(db, "SELECT * FROM revisions WHERE revision_id=?", key)
        require(not project_id or r["project_id"] == project_id, "not_found", 404)
        project(db, r["project_id"], history=history)
        if path:
            require("code/" + relative(path) in r["manifest"]["files"], "not_found", 404)
        matches = all_rows(
            db,
            "SELECT DISTINCT c.* FROM citations c JOIN applications a USING(project_id,citation_id)"
            " WHERE a.revision_id=? AND (? OR c.detached_at IS NULL) AND (? IS NULL OR a.path=?)",
            key,
            history,
            path,
            path,
        )
        return {
            **r,
            "citations": [
                projection(db, api.store.root, c, revision=key, path=path) for c in matches
            ],
        }

    return api.read(read)
