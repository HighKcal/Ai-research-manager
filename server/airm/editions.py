"""Paper metadata is inert. Only the local administrator can check a private original."""

import os
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import Field

from .access import Api, Write
from .catalog import Input
from .common import Problem, Record, digest, encode, now, require, uid
from .db import DB, Store, all_rows, control, event, expect, one
from .files import MAX_INPUT, beneath, read_fd, relative, root_handle

router = APIRouter()


class Note(Input):
    kind: Literal["author", "personal", "ai_summary", "ai_translation", "reproduction"]
    body: str = Field(min_length=1, max_length=8000)


class Edition(Input):
    label: str = Field(default="", max_length=256)
    stage: str = Field(default="", max_length=100)
    source: str = Field(default="", max_length=1200)
    notes: list[Note] = Field(default_factory=list, max_length=20)


class NewEdition(Write):
    edition: Edition


class Verify(Write):
    label: str = Field(min_length=1, max_length=256)
    stage: str = Field(default="", max_length=100)
    source: str = Field(min_length=1, max_length=1200)
    checked_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    scope: str = Field(min_length=1, max_length=1000)
    original: str | None = Field(default=None, max_length=1024)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


def add_notes(
    db: DB,
    device: str,
    values: list[Note],
    *,
    edition: str | None = None,
    citation: str | None = None,
):
    for note in values:
        db.execute(
            "INSERT INTO notes VALUES(?,?,?,?,?,?,?)",
            (uid(), citation, edition, device, note.kind, note.body, now()),
        )


def notes(db: DB, kind: Literal["edition", "citation"], key: str) -> list[Record]:
    return all_rows(
        db, f"SELECT note_id,kind,body,created_at FROM notes WHERE {kind}_id=? ORDER BY rowid", key
    )


def edition(db: DB, key: str) -> Record:
    return one(db, "SELECT * FROM editions WHERE edition_id=?", key)


def paper(db: DB, key: str) -> Record:
    return one(db, "SELECT * FROM papers WHERE paper_id=? AND owner='local'", key)


def original(root: Path, path: str, previous: Record | None = None) -> Record:
    relative(path)
    require(not any(p.startswith(".") for p in Path(path).parts), "unsafe_path")
    with root_handle(root / "papers") as fd, beneath(fd, path) as source:
        st = os.fstat(source)
        info = [st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns]
        require(st.st_size > 0, "empty_original")
        if previous and info == previous["file_stat"]:
            sha = previous["sha256"]
        else:
            sha = digest(read_fd(source, MAX_INPUT))
        return {"sha256": sha, "file_stat": info}


def matches(root: Path, e: Record) -> bool:
    if not e["original"]:
        return True
    try:
        return original(root, e["original"], e)["sha256"] == e["sha256"]
    except Problem, OSError:
        return False


def current(root: Path, e: Record) -> Record:
    if e["state"] == "verified" and not matches(root, e):
        return {**e, "state": "needs_check"}
    return e


def verified(root: Path, db: DB, key: str, version: int) -> Record:
    e = current(root, edition(db, key))
    expect(e, version)
    require(e["state"] == "verified", "verify_first", 409)
    return e


def evidence_change(
    db: DB, e: Record, device: str | None, data: Record, reason: str | None
) -> Record:
    version = e["version"] + 1
    state = "needs_check" if reason else "verified"
    db.execute(
        "UPDATE editions SET state=?,version=? WHERE edition_id=?",
        (state, version, e["edition_id"]),
    )
    db.execute(
        "INSERT INTO verifications VALUES(?,?,?,?,?,?,?,?)",
        (uid(), e["edition_id"], version, device, now(), encode(data), state, reason),
    )
    event(db, "evidence", e["edition_id"], version)
    return {
        "kind": "edition",
        "edition_id": e["edition_id"],
        "paper_id": e["paper_id"],
        "state": state,
        "reason": reason,
        "version": version,
    }


def observe_originals(store: Store):
    """Persist detected changes independently of read-only GETs."""
    with store.tx() as db:
        rows = all_rows(
            db, "SELECT * FROM editions WHERE state='verified' AND original IS NOT NULL"
        )
    for saved in rows:
        if matches(store.root, saved):
            continue
        with store.tx(True) as db:
            latest = edition(db, saved["edition_id"])
            if saved["version"] == latest["version"]:
                evidence_change(db, latest, None, {}, "original_changed")


def add_edition(db: DB, actor: Record, p: Record, data: Edition) -> Record:
    key = uid()
    db.execute(
        "INSERT INTO editions(edition_id,paper_id,label,stage,source,created_at) VALUES(?,?,?,?,?,?)",
        (key, p["paper_id"], data.label, data.stage, data.source, now()),
    )
    add_notes(db, actor["device_id"], data.notes, edition=key)
    db.execute("UPDATE papers SET version=version+1 WHERE paper_id=?", (p["paper_id"],))
    event(db, "evidence", p["paper_id"], p["version"] + 1)
    event(db, "evidence", key, 1)
    return {
        "kind": "edition",
        "paper_id": p["paper_id"],
        "edition_id": key,
        "state": "draft",
        "version": 1,
    }


@router.post("/papers/{key}/editions")
def create_edition(key: str, body: NewEdition, api: Api):
    def commit(db: DB, a: Record):
        p = paper(db, key)
        expect(p, body.version)
        return add_edition(db, a, p, body.edition)

    return api.write(body, commit, status=201)


@router.get("/original")
def inspect_original(path: str, api: Api):
    def read(db: DB, a: Record):
        return {"sha256": original(api.store.root, path)["sha256"]}

    return api.read(read, admin=True)


@router.post("/editions/{key}/verify")
def verify(key: str, body: Verify, api: Api):
    info: Record = {}

    def prepare(db: DB, a: Record):
        e = edition(db, key)
        expect(e, body.version)
        try:
            d = date.fromisoformat(body.checked_on)
        except ValueError:
            raise Problem(422, "invalid_date") from None
        require(d <= datetime.now(UTC).date(), "invalid_date")
        require(
            re.fullmatch(
                r"(?:arXiv:)?(?:[0-9]{4}\.[0-9]{4,5}|[a-zA-Z.-]+/[0-9]{7})v[1-9][0-9]*",
                body.label,
                re.IGNORECASE,
            )
            or (
                re.fullmatch(r"(?:doi:)?10\.[0-9]{4,9}/[^\s]+", body.label, re.IGNORECASE)
                and body.stage
            ),
            "edition_required",
        )
        require(bool(body.original) == bool(body.sha256) and body.original != "", "hash_required")

        def check():
            if body.original:
                try:
                    info.update(original(api.store.root, body.original))
                except OSError, Problem:
                    if not e["original"]:
                        raise Problem(409, "original_unavailable") from None

        return check

    def commit(db: DB, a: Record):
        e = edition(db, key)
        expect(e, body.version)
        facts = body.model_dump(exclude={"op_id", "version"})
        reason = None
        if any(
            e[field] and e[field] != facts[field]
            for field in ("label", "stage", "source", "original", "sha256")
        ):
            reason = "edition_conflict"
        if body.original and (
            body.sha256 != info.get("sha256") or not matches(api.store.root, {**facts, **info})
        ):
            reason = "original_changed"
        if not reason:
            db.execute(
                "UPDATE editions SET label=?,stage=?,source=?,scope=?,checked_on=?,original=?,sha256=?,file_stat_json=? WHERE edition_id=?",
                (
                    body.label,
                    body.stage,
                    body.source,
                    body.scope,
                    body.checked_on,
                    body.original,
                    body.sha256,
                    encode(info.get("file_stat")),
                    key,
                ),
            )
        return evidence_change(db, e, a["device_id"], facts, reason)

    return api.write(body, commit, admin=True, prepare=prepare)


def public_edition(db: DB, root: Path, e: Record, admin: bool, detail: bool = False) -> Record:
    entry = {**current(root, e)}
    entry.pop("file_stat")
    if not admin:
        entry.pop("original")
    if detail:
        entry["notes"] = notes(db, "edition", e["edition_id"])
        proofs = all_rows(
            db,
            "SELECT * FROM verifications WHERE edition_id=? ORDER BY edition_version",
            e["edition_id"],
        )
        for proof in proofs:
            if not admin:
                proof["evidence"].pop("original", None)
        entry["verifications"] = proofs
    return entry


def library(db: DB, root: Path, admin: bool) -> Record:
    papers = all_rows(db, "SELECT * FROM papers WHERE owner='local' ORDER BY rowid DESC")
    by_id = {p["paper_id"]: p for p in papers}
    for p in papers:
        p["editions"] = []
        p["candidates"] = [
            r["paper_id"]
            for r in papers
            if r != p
            and (
                p["title"].casefold() == r["title"].casefold()
                or (p["identifier"] and p["identifier"].casefold() == r["identifier"].casefold())
            )
        ]
    for e in all_rows(db, "SELECT * FROM editions ORDER BY rowid DESC"):
        by_id[e["paper_id"]]["editions"].append(public_edition(db, root, e, admin))
    return {"papers": papers, "papers_version": control(db)["papers_version"]}


@router.get("/papers")
def list_papers(api: Api):
    return api.read(lambda db, a: library(db, api.store.root, a["role"] == "admin"))
