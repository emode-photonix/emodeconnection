#!/bin/sh
# Upgrade a real emodeconnection 1.1.25 install to this checkout's emode and shim,
# and check that emode-install and emode-mcp survive (emode-photonix/emode#2124).
#
# 1.1.25 is the last release in which the emodeconnection distribution was the whole
# client, and its RECORD lists both console scripts. pip installs emode (which writes
# them) before it uninstalls 1.1.25 (which deletes the paths its RECORD lists), so the
# shim has to declare the same scripts for pip to write them again.
#
# Three cases, each in a clean venv:
#   A. pip install -U "emodeconnection[mcp]", the upgrade a customer runs.
#   B. pip install "emode[mcp]" next to 1.1.25 first, then pip install -U emodeconnection.
#   C. case A with uv pip, which orders its uninstalls and installs differently from pip.
#
# Needs network access (1.1.25 and the dependencies come from PyPI) and uv, to build
# the two wheels and for case C. Usage: sh tests/upgrade_from_1_1_25.sh [python], default python3.
set -eu
python=${1:-python3}
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

uv build --quiet --wheel --out-dir "$work/dist" "$root"
uv build --quiet --wheel --out-dir "$work/dist" "$root/packaging/emodeconnection"
emode_whl=$(ls "$work"/dist/emode-*.whl)
shim_whl=$(ls "$work"/dist/emodeconnection-*.whl)
version=$("$python" -c "
import tomllib
with open('$root/pyproject.toml', 'rb') as f:
    print(tomllib.load(f)['project']['version'])
")

check() {
  venv=$1
  for script in emode-install emode-mcp; do
    if [ ! -x "$venv/bin/$script" ]; then
      echo "FAIL ($2): $script is missing after the upgrade" >&2
      exit 1
    fi
  done
  "$venv/bin/emode-install" --help > /dev/null
  # Captured first: in a pipeline only grep's status counts, so a crash would pass.
  schemas=$("$venv/bin/emode-mcp" --schemas)
  printf '%s\n' "$schemas" | grep emode_open > /dev/null
  # emodeconnection is now the shim over emode, not 1.1.25's own package
  "$venv/bin/python" -W ignore -c "
import emode, emodeconnection
assert emodeconnection.EMode is emode.EMode, emodeconnection.__file__
from importlib.metadata import version
assert version('emodeconnection') == '$version', version('emodeconnection')
assert version('emode') == '$version', version('emode')
"
  echo "ok ($2)"
}

# A: upgrade the old package in place
"$python" -m venv "$work/a"
"$work/a/bin/python" -m pip install --quiet --disable-pip-version-check 'emodeconnection[mcp]==1.1.25'
"$work/a/bin/python" -m pip install --quiet --disable-pip-version-check \
  -U "emodeconnection[mcp] @ file://$shim_whl" "emode[mcp] @ file://$emode_whl"
check "$work/a" 'upgrade emodeconnection'

# B: install emode next to 1.1.25, then upgrade the old package
"$python" -m venv "$work/b"
"$work/b/bin/python" -m pip install --quiet --disable-pip-version-check 'emodeconnection[mcp]==1.1.25'
"$work/b/bin/python" -m pip install --quiet --disable-pip-version-check \
  "emode[mcp] @ file://$emode_whl"
"$work/b/bin/python" -m pip install --quiet --disable-pip-version-check \
  -U "emodeconnection @ file://$shim_whl" "emode @ file://$emode_whl"
check "$work/b" 'emode first, then upgrade emodeconnection'

# C: case A with uv pip
"$python" -m venv "$work/c"
uv pip install --quiet --python "$work/c/bin/python" 'emodeconnection[mcp]==1.1.25'
uv pip install --quiet --python "$work/c/bin/python" \
  -U "emodeconnection[mcp] @ file://$shim_whl" "emode[mcp] @ file://$emode_whl"
check "$work/c" 'upgrade emodeconnection with uv pip'
