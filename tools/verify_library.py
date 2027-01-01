"""Verify the published PIECE source snapshot offline. No archive member is executed."""
from collections import Counter
import hashlib
import io
import lzma
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "docs/library"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads((LIB / path).read_bytes())


def members(path, digest):
    if sha(path.read_bytes()) != digest:
        raise ValueError(f"Unexpected digest for {path}")
    seen = set()
    unpacked = lzma.decompress(path.read_bytes())
    with tarfile.open(fileobj=io.BytesIO(unpacked), mode="r:") as archive:
        for entry in archive:
            name = entry.name
            if (not entry.isfile() or entry.size > 2_000_000 or name in seen
                    or any(s in ("", ".", "..") for s in name.split("/"))
                    or "\\" in name or ":" in name):
                raise ValueError(f"Unexpected entry {name}")
            seen.add(name)
            yield name, archive.extractfile(entry).read()


def verify():
    data = read("index.json")
    expected = {(x["archive"], x["id"], r) for x in data["cases"] for r in x["revisions"]}
    if len(expected) != data["revisions"]:
        raise ValueError("Duplicate revision")
    sources, evidence = set(), Counter()
    learned = read("learned.json")["skills"]
    assert len({x["id"] for x in learned}) == len(learned)
    by_trial = {}
    for x in learned:
        key = (x["collection"], x["case"], x["revision"])
        by_trial.setdefault(key, []).append(x)
    curated = {x["program_sha256"] for x in json.loads((ROOT / "inference/manifest.json").read_bytes())["programs"]}
    for info in data["archives"]:
        name = info["file"]
        archive = LIB / name
        assert archive.stat().st_size == info["bytes"]
        hashes, meta = {}, {}
        for member, raw in members(archive, info["sha256"]):
            case, rev, leaf = member.split("/")
            key = (name, case, rev)
            if leaf == "program.py":
                digest = sha(raw)
                if digest not in sources:
                    compile(raw, member, "exec")
                for skill in by_trial.pop((info["collection"], case, rev), []):
                    assert digest == skill["program_sha256"]
                    start, end = skill["lines"]
                    lines = raw.decode("utf-8-sig").splitlines()
                    assert 1 <= start <= end <= len(lines)
                    assert lines[start - 1].lstrip().startswith("def " + skill["name"] + "(")
                hashes[key] = digest
                sources.add(digest)
            elif leaf == "metadata.json":
                row = json.loads(raw)
                evidence[row["evidence"]] += 1
                meta[key] = row["sha256"]
            else:
                raise ValueError(member)
        assert hashes == meta and len(meta) == info["count"] and meta.keys() <= expected
        expected.difference_update(meta)
    assert not expected and len(sources) == data["distinct_sources"] and curated <= sources
    assert evidence["recorded"] == data["recorded"] and sum(evidence.values()) == data["revisions"]
    assert not by_trial
    checks = read("helpers/index.json")
    files = {r["path"]: r["sha256"] for r in checks["records"]}
    for name, raw in members(LIB / "helpers/helpers.tar.xz", checks["archive_sha256"]):
        assert files.pop(name) == sha(raw)
        compile(raw, name, "exec")
    assert not files
    ops = read("operators/index.json")
    fragments = {f'fragments/{f["id"]}.py.txt' for f in read("operators/snippets.json")}
    for archive in ops["archives"]:
        path = LIB / "operators" / archive["file"]
        assert path.stat().st_size == archive["bytes"]
        for name, raw in members(path, archive["sha256"]):
            if name.endswith(".py.txt") and name.startswith("fragments/"):
                fragments.remove(name)
                compile(raw, name, "exec")
            elif name.endswith(".py"):
                compile(raw, name, "exec")
    assert not fragments
    print(f'Checked {data["revisions"]} revision records, {len(sources)} distinct programs, '
          f'{len(checks["records"])} inspections and {len(ops["cards"])} method cards.')


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run verification without -O.")
    verify()
