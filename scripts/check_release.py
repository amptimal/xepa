"""Check a release bundle against clean Git HEAD and its build-time checksums."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
VERSION = WORKSPACE["package"]["version"]
SPDX = "PolyForm-Noncommercial-1.0.0"
REPO = "https://github.com/amptimal/xepa"
LEGAL = ["LICENSE", "NOTICE", "COMMERCIAL-LICENSE.md"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def clean():
    require(not git("status", "--porcelain", "--untracked-files=no"), "dirty checkout")
    return git("rev-parse", "HEAD")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_path(name):
    parts = PurePosixPath(name).parts
    require(parts and not name.startswith("/") and ".." not in parts and "\\" not in name,
            f"invalid member {name}")
    require(not set(parts).intersection({"benchmarks", "vendor", "cases", ".git", "CLAUDE.md",
                                         "xepa-frontier", "xepa-review", "emps.rs"}),
            f"unexpected research file {name}")


def read_tar(path, prefix):
    files = {}
    with tarfile.open(path) as archive:
        for item in archive:
            check_path(item.name)
            if item.isdir():
                continue
            require(item.isfile() and item.name.startswith(prefix + "/"), f"invalid {item.name}")
            name = item.name[len(prefix) + 1:]
            require(name not in files, f"duplicate {item.name}")
            files[name] = archive.extractfile(item).read()
    return files


def check_source(path, revision):
    # Compare bytes and modes to Git objects, independently of the extracted build.
    approved = ROOT / "scripts/public-files.txt"
    names = set((approved.read_text() if approved.exists() else
                 git("ls-tree", "-r", "--name-only", revision)).splitlines())
    files = read_tar(path, "xepa-source")
    require(files.keys() == names, f"source list differs: {names ^ files.keys()}")
    tree = {}
    for line in git("ls-tree", "-r", revision).splitlines():
        attrs, name = line.split("\t", 1)
        mode, _, blob = attrs.split()
        tree[name] = (mode, blob)
    with tarfile.open(path) as archive:
        require(archive.pax_headers.get("comment") == revision, "wrong source revision")
        for name, data in files.items():
            entry = archive.getmember("xepa-source/" + name)
            obj = b"blob %d\0" % len(data) + data
            mode = "100755" if entry.mode & 0o111 else "100644"
            require(tree[name] == (mode, hashlib.sha1(obj).hexdigest()), f"source mismatch: {name}")
    license_text = files["LICENSE"]
    require(b"Required Notice: Copyright Amptimal LLC (https://amptimal.com)" in license_text
            and SPDX.encode() in license_text, "missing license notice")
    notices = set(line.split("  ")[0] for line in files["NOTICE"].decode().splitlines())
    for lock in ["Cargo.lock", "python/xepa/Cargo.lock"]:
        for package in tomllib.loads(files[lock].decode())["package"]:
            if "source" in package:
                key = f"{package['name']} {package['version']}"
                require(key in notices, f"missing dependency notice: {key}")
    for name in LEGAL:
        require(files["python/xepa/" + name] == files[name], f"Python {name} mismatch")
    return files


def check_bytes(data, name):
    # Catch build paths even in stripped native binaries and embedded metadata.
    require(not re.search(rb"/(?:Users|home|private/var|private/tmp|root/\.cargo|tmp/xepa)[/.-]", data),
            f"build path exposed in {name}")


def check_packages(folder, source, revision):
    expected = {f"xepa-{VERSION}-source.tar.gz", f"xepa-{VERSION}.tar.gz"}
    for member in WORKSPACE["members"]:
        key = f"{Path(member).name}-{VERSION}"
        expected.add(key + ".crate")
        crate = read_tar(folder / (key + ".crate"), key)
        meta = tomllib.loads(crate["Cargo.toml"].decode())["package"]
        require(meta["license"] == SPDX and meta["repository"] == REPO and
                meta["version"] == VERSION, f"bad metadata in {key}")
        require(crate["LICENSE"] == source["LICENSE"] and
                crate["NOTICE"] == source[member + "/NOTICE"], f"legal files in {key}")
        for path, data in source.items():
            if path.startswith(member + "/"):
                rel = path[len(member)+1:]
                require(crate[rel if rel != "Cargo.toml" else "Cargo.toml.orig"] == data,
                        f"crate source differs: {path}")

    sdist = read_tar(folder / f"xepa-{VERSION}.tar.gz", f"xepa-{VERSION}")
    for path, data in source.items():
        if path.startswith(("src/", "python/xepa/")) and path.endswith(
                (".rs", ".metal", ".m", ".c", ".h", "Cargo.lock", "LICENSE", "NOTICE")):
            require(sdist[path] == data, f"sdist differs: {path}")
    for name in LEGAL:
        require(sdist[name] == source[name], f"sdist {name} differs")
    project = tomllib.loads(sdist["pyproject.toml"].decode())["project"]
    require(project["version"] == VERSION and project["license"] == SPDX, "sdist metadata")

    wheel, = folder.glob(f"xepa-{VERSION}-*.whl")
    expected.add(wheel.name)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate wheel member")
        for name in names:
            check_path(name)
            check_bytes(archive.read(name), name)
        info = f"xepa-{VERSION}.dist-info"
        meta = archive.read(f"{info}/METADATA").decode().splitlines()
        require(f"Version: {VERSION}" in meta and f"License-Expression: {SPDX}" in meta,
                "incorrect wheel metadata")
        for name in LEGAL:
            require(archive.read(f"{info}/licenses/{name}") == source[name], name)
        sbom, = [n for n in names if n.endswith(".cyclonedx.json")]
        require(json.loads(archive.read(sbom))["components"], "empty SBOM")
        extension, = [name for name in names if name.endswith(".so")]
        require(revision.encode() in archive.read(extension), "wheel revision differs")

    cli, = folder.glob(f"xepa-solve-{VERSION}-*.tar.gz")
    expected.add(cli.name)
    tools = read_tar(cli, cli.name.removesuffix(".tar.gz"))
    require(set(tools) == {"xepa-solve", *LEGAL}, "unexpected CLI package contents")
    for name in LEGAL:
        require(tools[name] == source[name], f"CLI {name} differs")
    check_bytes(tools["xepa-solve"], "CLI")
    require(revision.encode() in tools["xepa-solve"], "CLI revision differs")
    return expected


def verify(folder, build_revision=None):
    revision = clean()
    if build_revision:
        require(build_revision == revision, "HEAD changed during the build")
    source = check_source(folder / f"xepa-{VERSION}-source.tar.gz", revision)
    names = check_packages(folder, source, revision)
    files = {p.name for p in folder.iterdir()}
    require(all(p.is_file() and not p.is_symlink() for p in folder.iterdir()), "unexpected path")
    metadata = {"SHA256SUMS", "release.json"}
    require(files == (names if build_revision else names | metadata), "unexpected bundle contents")
    hashes = {name: digest(folder / name) for name in sorted(names)}
    manifest = json.dumps({"commit": revision, "version": VERSION, "sha256": hashes}, indent=2) + "\n"
    hashes["release.json"] = hashlib.sha256(manifest.encode()).hexdigest()
    sums = "".join(f"{value}  {key}\n" for key, value in hashes.items())
    for name, data in [("release.json", manifest), ("SHA256SUMS", sums)]:
        if build_revision:
            with (folder / name).open("x") as handle:
                handle.write(data)
        else:
            require((folder / name).read_text() == data, f"mismatched revision or hashes in {name}")
    print(f"Verified {len(names)} artifacts against {revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--record-build", metavar="COMMIT", help="only for a new isolated build")
    args = parser.parse_args()
    verify(args.folder, args.record_build)
