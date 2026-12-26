"""Reproduce the reviewed V1/GPU combination without a checkout, index or branch change."""

import argparse
import csv
import difflib
import hashlib
import io
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
V1 = "695935c5a27d6d544fe94b40d1dba3f2058934af"
GPU = "d29fa07ea3e2fc8c9c092fcaf55389d98e77bc49"
REVIEW = "67016566f8948b2940620cb70c940559fe2efc84"
REVIEW_HASH = "35d4514d9ccb95840460af54edcc17565a25cd95bc7e172bafdcba7d96143781"
EXCHANGE = "2b5ed6e56a8ce5361dbc49c762fee7b2a7692dda"
EXCHANGE_START = "239eec7189915117e9dda0ff280b256845dab0e233753c16151553259e2b65c6"
EXCHANGE_PATCH = "99e70a4b8b4fe586fba831e578c29099b6fa31c8d2656930a9908891b41c7fef"
EXCHANGE_RESULT = "c4461da9b4388522595f498ec9c5113d13d846f0413a7e1ce87944af0341c0ee"
PATCH = "fc6aa12d855a30d68da5941eb3a4f11e9dc35077a6ebc0bbfd2231351f310044"
PATHS = "540a6d70bd7ba814e328feddee971a984a00e695639f27100698c6128bae4347"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=SOURCE)


def tip(ref, base):
    head = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    git("merge-base", "--is-ancestor", base, head)
    return head


def sha(data):
    return "-" if data is None else hashlib.sha256(data).hexdigest()


def tree(commit):
    files = {}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", commit))) as archive:
        for entry in archive:
            if entry.isdir():
                continue
            path = Path(entry.name)
            if (
                not entry.isfile()
                or entry.mode & 0o111
                or path.is_absolute()
                or {".git", ".."}.intersection(path.parts)
                or "\\" in entry.name
                or not entry.name.isprintable()
            ):
                raise ValueError(f"unsupported Git entry: {entry.name}")
            stream = archive.extractfile(entry)
            if stream is None:
                raise ValueError(f"missing Git blob: {entry.name}")
            files[entry.name] = stream.read()
    return files


def write_tree(root, files):
    root.mkdir()
    for name, data in files.items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as stream:
            stream.write(data)


def patched_copy(root, base, patch):
    write_tree(root, base)
    command = ["patch", "-s", "-p1", "--batch", "--forward", "--fuzz=0", "--no-backup-if-mismatch"]
    for options in (["--dry-run"], []):
        subprocess.run([*command, *options], input=patch, cwd=root, check=True)
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def apply_verified(base, evidence, temp):
    patch = (evidence / "Final-gpu.patch").read_bytes()
    inventory = (evidence / "Final-paths.tsv").read_bytes()
    if (sha(patch), sha(inventory)) != (PATCH, PATHS):
        raise ValueError("unexpected handoff package")
    output = patched_copy(temp / "verified", base, patch)
    changed = {
        name: (sha(base.get(name)), sha(blob))
        for name, blob in output.items()
        if base.get(name) != blob
    }
    expected = {
        r["path"]: (r["before_sha256"], r["after_sha256"])
        for r in csv.DictReader(io.StringIO(inventory.decode()), delimiter="\t")
    }
    if changed != expected or base.keys() - output.keys():
        raise ValueError("handoff tree mismatch")
    return output


def reviewed_overlap(old, new, combined):
    """Align only the pinned REVIEW inputs. Later conflicts always require review."""

    def imports(data):
        return next(x for x in data.splitlines() if x.startswith(b"from .access import "))

    for path in ("server/airm/conversations.py", "server/airm/experiments.py"):
        # Keep the V1 withdrawal types alongside the GPU imports.
        before, after = imports(old[path]), imports(new[path])
        for files in (old, combined):
            files[path] = files[path].replace(before, after)

    def receipt(data):
        start = data.index(b'                result.operation === "closed"')
        return data[start : data.index(b"\n              );", start)]

    path = "web/src/workspace.ts"
    # Withheld receipts take precedence over the GPU advice and generic messages.
    v1, gpu = receipt(new[path]), receipt(combined[path])
    prefix = v1[: v1.index(b'                    : result.kind === "request"')]
    suffix = gpu[gpu.index(b'                  : result.kind === "gpu_advice"') :]
    old[path] = old[path].replace(receipt(old[path]), v1)
    merged = prefix + b"  " + suffix.replace(b"\n", b"\n  ")
    combined[path] = combined[path].replace(gpu, merged)

    path = "docs/HANDOFF.md"
    if not combined[path].startswith(old[path]):
        raise ValueError("expected appended GPU handoff")
    combined[path] = new[path] + combined[path][len(old[path]) :]
    old[path] = new[path]


def replay(temp, combined, base, next_tree):
    conflicts = []
    for name in sorted(base.keys() | next_tree.keys()):
        old, new, current = base.get(name), next_tree.get(name), combined.get(name)
        if old == new or current == new:
            continue
        if old != current:
            if None in (current, old, new):
                conflicts.append(name)
                continue
            for part, content in zip(("current", "old", "new"), (current, old, new), strict=True):
                (temp / part).write_bytes(content)
            # Only file contents under our temporary directory. No repository merge.
            result = subprocess.run(
                ["git", "merge-file", "-p", "current", "old", "new"],
                check=False,
                cwd=temp,
                stdout=subprocess.PIPE,
            )
            if result.returncode:
                conflicts.append(name)
                continue
            new = result.stdout
        if new is None:
            del combined[name]
        else:
            combined[name] = new
    if conflicts:
        raise ValueError("review required: " + ", ".join(conflicts))


def integrated_base(develop, gpu):
    """After the first GPU merge, preserve its resolutions and replay only new work."""
    bases = git("merge-base", "--all", develop, gpu).decode().splitlines()
    if len(bases) != 1:
        raise ValueError("review required: multiple merge bases")
    base = bases[0]
    return base if git("merge-base", GPU, base).decode().strip() == GPU else None


def manifest(files):
    return "".join(f"{sha(files[name])}  {name}\n" for name in sorted(files)).encode()


def reviewed_exchange(temp, combined, gpu_base):
    """Resolve just the two overlapping files at EXCHANGE in the private copy.

    V1 keeps attachment and withdrawal types, trial proposals and stream framing.
    GPU-only advice validates its complete bounded reply before forwarding it.
    Subsequent GPU edits still go through replay and can raise a new conflict.
    """
    paths = ("server/airm/conversations.py", "server/airm/model_relay.py")
    pair = {p: combined[p] for p in paths}
    patch = (SOURCE / "tests/fixtures/gpu-advice.patch").read_bytes()
    if sha(manifest(pair)) != EXCHANGE_START or sha(patch) != EXCHANGE_PATCH:
        raise ValueError("review required: GPU advice and V1 conversation inputs")
    resolved = patched_copy(temp / "exchange", pair, patch)
    if sha(manifest(resolved)) != EXCHANGE_RESULT:
        raise ValueError("unexpected GPU advice and V1 conversation result")
    combined.update(resolved)
    gpu_base.update({p: git("show", f"{EXCHANGE}:{p}") for p in paths})


def patch_file(name, original, updated):
    return "".join(
        difflib.unified_diff(
            original.decode().splitlines(True),
            updated.decode().splitlines(True),
            "a/" + name,
            "b/" + name,
        )
    )


def align_archive_fixture(combined):
    """Keep the GPU preservation assertion when V1 supplies a real digest instead of 'hash'."""
    name = "server/tests/test_archive.py"
    original = combined[name]
    old = b'        assert r["plan_hash"] == "hash"\n'
    if old not in original or b"fingerprint(plan)" not in original:
        return None
    if sha(original) != "a1e1f9da591f7e2fabf70c12ac93720ada90155991eba6b882fd5a9bcc431acf":
        raise ValueError("review the updated archive migration fixture")
    combined[name] = original.replace(old, b'        assert r["plan_hash"] == fingerprint(plan)\n')
    return patch_file(name, original, combined[name])


def complete_test_streams(combined):
    """Make the in-memory GPU test double open the same streams as supervisor.enter."""
    name = "server/tests/test_gpu_queue.py"
    original = combined[name]
    if sha(original) != "2ea180e72dbc0025c4b2f7ad2f4119c3fbc5dc7ebb4e247139f1c03eb4dcb3b5":
        raise ValueError("review the updated GPU test double before adapting it")
    before = b'        if self.hook:\n            self.hook("before", r, actual)\n'
    if original.count(before) != 1:
        raise ValueError("unexpected payload entry")
    added = b'        for stream in ("stdout", "stderr"):\n            (folder / stream).touch(exist_ok=False)\n'
    combined[name] = original.replace(before, added + before)
    return patch_file(name, original, combined[name])


def prepare(evidence, parent, develop, gpu, *, gpu_test_streams=False):
    trees = git("worktree", "list", "--porcelain", "-z").split(b"\0")
    roots = [Path(os.fsdecode(row[9:])) for row in trees if row.startswith(b"worktree ")]
    if any(parent.is_relative_to(root) for root in [*roots, evidence.parent]):
        raise ValueError("use a separate private directory outside worktrees and evidence")
    dev_head, gpu_head = tip(develop, REVIEW), tip(gpu, GPU)
    integrated = integrated_base(dev_head, gpu_head)
    if integrated and gpu_test_streams:
        raise ValueError("use the historical pre-merge inputs for the stream fixture")
    v1, reviewed = tree(V1), tree(REVIEW)
    dev_tree, gpu_tree = tree(dev_head), tree(gpu_head)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        work = Path(directory)
        combined = apply_verified(v1, evidence, work)
        reviewed_overlap(v1, reviewed, combined)
        replay(work, combined, v1, reviewed)
        fixed = sha(manifest(combined))
        if fixed != REVIEW_HASH:
            raise ValueError("reconstructed tree does not match the reviewed files")
        exchange = False
        if integrated:
            combined = dev_tree.copy()
            replay(work, combined, tree(integrated), gpu_tree)
        else:
            replay(work, combined, reviewed, dev_tree)
            gpu_base = tree(GPU)
            history = git("rev-list", "--ancestry-path", f"{GPU}..{gpu_head}").splitlines()
            exchange = EXCHANGE.encode() in history
            if exchange:
                reviewed_exchange(work, combined, gpu_base)
            replay(work, combined, gpu_base, gpu_tree)
    raw = manifest(combined)
    archive_patch = None if integrated else align_archive_fixture(combined)
    patch = complete_test_streams(combined) if gpu_test_streams else None
    destination = Path(tempfile.mkdtemp(prefix="airm-check-", dir=parent))
    if patch or archive_patch:
        (destination / "unadjusted.sha256").write_bytes(raw)
    if archive_patch:
        (destination / "archive-plan.patch").write_text(archive_patch)
    if patch:
        (destination / "gpu-test-streams.patch").write_text(patch)
    write_tree(destination / "source", combined)
    for name, files in (("develop", dev_tree), ("gpu", gpu_tree), ("source", combined)):
        (destination / f"{name}.sha256").write_bytes(manifest(files))
    report = (
        f"develop {dev_head}\ngpu {gpu_head}\nreview {fixed}\nsource {sha(manifest(combined))}\n"
    )
    if integrated:
        report += f"integrated_base {integrated}\n"
    if exchange:
        report += f"exchange {EXCHANGE}\nexchange_patch {EXCHANGE_PATCH}\n"
        report += f"exchange_before {EXCHANGE_START}\nexchange_after {EXCHANGE_RESULT}\n"
    if patch or archive_patch:
        report += f"unadjusted {sha(raw)}\n"
    if archive_patch:
        report += f"archive_patch {sha(archive_patch.encode())}\n"
    if patch:
        report += f"fixture_patch {sha(patch.encode())}\n"
    (destination / "heads.txt").write_text(report)
    print(report + str(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--develop", default="develop")
    parser.add_argument("--gpu", default="feature/gpu-optimization")
    parser.add_argument(
        "--gpu-test-streams",
        action="store_true",
        help="add empty stdout/stderr to the GPU test payload only",
    )
    args = parser.parse_args()
    os.umask(0o077)
    prepare(
        args.evidence.resolve(strict=True),
        args.parent.resolve(strict=True),
        args.develop,
        args.gpu,
        gpu_test_streams=args.gpu_test_streams,
    )
