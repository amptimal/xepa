"""Normalize maturin's absolute local package references and rehash wheel RECORD."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def normalize(wheel, source):
    prefix = source.resolve().as_uri()
    with zipfile.ZipFile(wheel) as archive:
        contents = {info.filename: (info, archive.read(info)) for info in archive.infolist()}
    if sys.platform == "darwin":
        extension, = [name for name in contents if name.endswith(".so")]
        info, binary = contents[extension]
        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp) / "xepa.so"
            library.write_bytes(binary)
            subprocess.run(["strip", "-S", "-x", library], check=True)
            subprocess.run(["codesign", "--force", "--sign", "-", library], check=True)
            subprocess.run(["codesign", "--verify", library], check=True)
            contents[extension] = (info, library.read_bytes())
    record, = [name for name in contents if name.endswith(".dist-info/RECORD")]
    sbom, = [name for name in contents if name.endswith(".cyclonedx.json")]
    info, data = contents[sbom]
    # Keep all component/dependency references identical across the graph.
    text = data.decode().replace(prefix + "/", "file:///xepa/")
    text = text.replace(prefix + "#", "file:///xepa#")
    json.loads(text)
    contents[sbom] = (info, text.encode())
    output = io.StringIO()
    rows = csv.writer(output, lineterminator="\n")
    with zipfile.ZipFile(wheel.with_suffix(".tmp"), "w") as dest:
        for name, (info, data) in contents.items():
            if name == record:
                continue
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.writerow([name, "sha256=" + digest, len(data)])
            dest.writestr(info, data)
        rows.writerow([record, "", ""])
        dest.writestr(contents[record][0], output.getvalue().encode())
    wheel.with_suffix(".tmp").replace(wheel)


if __name__ == "__main__":
    normalize(Path(sys.argv[1]), Path(sys.argv[2]))
