#!/bin/sh
# Build from the committed source archive. Use an isolated Python environment.
set -eu
python3 -c 'import sys; sys.prefix != sys.base_prefix or sys.exit("Activate a disposable Python virtual environment first")'
[ "$#" -le 1 ] || { echo "usage: sh scripts/test_release.sh [NEW_DIRECTORY]" >&2; exit 1; }
dest=${1:-}
if [ -n "$dest" ]; then
    [ ! -e "$dest" ] && [ ! -L "$dest" ] || { echo "Choose a new directory" >&2; exit 1; }
    mkdir -p "$(dirname "$dest")"
    dest="$(cd "$(dirname "$dest")" && pwd -P)/$(basename "$dest")"
fi
root=$(pwd -P)
revision=$(git rev-parse HEAD)
git diff --quiet HEAD -- || { echo "Commit tracked edits first" >&2; exit 1; }
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')
out=$(mktemp -d)
out=$(cd "$out" && pwd -P)
trap 'rm -rf "$out"' EXIT
bundle="$out/bundle"
mkdir "$bundle"
source_file="$bundle/xepa-$version-source.tar.gz"
git archive --format=tar.gz --prefix=xepa-source/ "$revision" > "$source_file"
tar -xzf "$source_file" -C "$out"
cd "$out/xepa-source"
export CARGO_TARGET_DIR="$out/target"
export COPYFILE_DISABLE=1
export XEPA_RELEASE_REVISION="$revision"
# Remap Cargo's absolute dependency paths, including panic locations.
export CARGO_ENCODED_RUSTFLAGS="$(printf '%s\037%s' "--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo" "--remap-path-prefix=$out=/build")"
cargo build --locked --release -p xepa-bindings --lib --bin xepa-solve
lib="$CARGO_TARGET_DIR/release"
cc -std=c11 -Wall -Wextra -Werror -Isrc/xepa-bindings/include \
    src/xepa-bindings/tests/native.c -L"$lib" -lxepa_bindings \
    -Wl,-rpath,"$lib" -o "$out/native-test"
"$out/native-test"
"$lib/xepa-solve" src/xepa-bindings/tests/mps/range-pos.mps --algorithm auto --threads 2 \
    --crossover --solution-file "$out/range.sol"
python3 -c 'import sys; assert abs(float(open(sys.argv[1]).read()) - 8) < 1e-7' "$out/range.sol"

# Compile and run the published examples against the actual release libraries.
awk '/^```rust$/{show=1;next} /^```$/{show=0} show' README.md > "$out/example.rs"
rustc --edition=2024 -L "dependency=$lib/deps" --extern xepa_bindings="$lib/libxepa_bindings.rlib" \
    "$out/example.rs" -o "$out/example"
"$out/example" | grep -Fx 'status=Optimal objective=5'
"$lib/xepa-solve" src/xepa-bindings/tests/mps/gmi-cancellation.mps --algorithm mip --threads 1 \
    --mip-rel-gap 1e-4 > "$out/mip.log"
grep -E '^Final: status=Optimal obj=-3[.]750*e0 ' "$out/mip.log"

platform=$(rustc -vV | awk '/^host:/{print $2}')
cli="xepa-solve-$version-$platform"
mkdir "$out/$cli"
cp "$lib/xepa-solve" LICENSE NOTICE COMMERCIAL-LICENSE.md "$out/$cli/"
if [ "$(uname -s)" = Darwin ]; then
    # Mach-O linker debug maps can include object and toolchain paths.
    strip -S -x "$out/$cli/xepa-solve"
    codesign --force --sign - "$out/$cli/xepa-solve"
    codesign --verify "$out/$cli/xepa-solve"
fi
tar -czf "$bundle/$cli.tar.gz" -C "$out" "$cli"
mkdir "$out/install"
tar -xzf "$bundle/$cli.tar.gz" -C "$out/install"
"$out/install/$cli/xepa-solve" --version | grep -Fx "xepa-solve $version"
"$out/install/$cli/xepa-solve" src/xepa-bindings/tests/mps/range-pos.mps --algorithm simplex > "$out/installed.log"
grep -F 'Final: status=Optimal obj=-8.000000000000000e0' "$out/installed.log"
grep -Fx "Revision: $revision" "$out/installed.log"

# Verify each package against Cargo's temporary workspace registry.
CARGO_TARGET_DIR="$out/crates" cargo package --locked --workspace
cp "$out"/crates/package/*.crate "$bundle/"
cargo metadata --locked --manifest-path python/xepa/Cargo.toml --format-version 1 > /dev/null
maturin sdist -m python/xepa/Cargo.toml -o "$bundle"
tar -xzf "$bundle/xepa-$version.tar.gz" -C "$out"
(
    cd "$out/xepa-$version"
    # The sdist moves pyproject.toml to its root. Let it choose the manifest
    # so the wheel inherits the license files, URLs and extension features.
    maturin build --locked --release --compatibility pypi -o "$bundle"
)
python3 scripts/wheel_paths.py "$bundle"/*.whl "$out/xepa-$version"
python3 -m pip install --no-index --no-deps --force-reinstall "$bundle"/*.whl
python3 -c 'import os, xepa; assert xepa.build_revision == os.environ["XEPA_RELEASE_REVISION"]'
awk '/^```python$/{show=1;next} /^```$/{show=0} show' README.md > "$out/example.py"
echo 'assert abs(sol.objective - 5) < 1e-7 and abs(revised.objective - 8) < 1e-7' >> "$out/example.py"
python3 "$out/example.py"
python3 -m unittest discover -s python/xepa
python3 tests/mip_session_differential.py --count 100
python3 tests/lp_session_differential.py --count 100
python3 tests/callback_differential.py --count 100
python3 tests/sparse_qp_differential.py --count 100
python3 tests/sparse_miqp_differential.py --count 100
cd "$root"
python3 scripts/check_release.py "$bundle" --record-build "$revision"
python3 scripts/check_release.py "$bundle"
if [ -n "$dest" ]; then
    mkdir "$dest"
    cp "$bundle"/* "$dest/"
    python3 scripts/check_release.py "$dest"
fi
