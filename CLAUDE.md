# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**emode** (formerly `emodeconnection`, which remains as a shim over it, see `packaging/emodeconnection`) is the client library for EMode's mode solver. It is the only piece
of the system that runs inside the customer's own Python environment: it is pip-installed
from PyPI, opens a socket to the EMode solver process, and exchanges length-prefixed JSON
messages with it.

The dependency runs one way — the solver depends on this library, never the reverse. This
library must never import from the solver. It has to stand on its own in the customer's
environment, where the solver's source is not present.

Python >= 3.10, kept deliberately low: customers run this in whatever environment they
already have.

This repository is **public**. The solver's own source is not, so nothing here should
name its internal files, classes, or paths — describe the wire contract from this side.

## Tracking work

Open work lives in GitHub issues, never in lists in this repo, and every issue is on the
emode-photonix organization's EMode project. This repository and its issues are public,
so an issue here describes only the client side and the wire contract.

- A bug or follow-up you find and do not fix becomes an issue here (when this repo's code
  fixes it), with exactly one `type:` label and one or two `area:` labels.
- TODO comments name their issue: `# TODO(#12): ...`.
- Issues track `dev`. A PR says `Fixes #12`, and the issue closes when the PR merges into
  `dev` (`.github/workflows/close-issues-on-dev.yml`), not before.
- A release's work is its milestone:
  `gh search issues --owner emode-photonix milestone:<version> --state open`.

## Branching, versioning, and release

Read this before changing `pyproject.toml`.

### Feature work

- Branch off `dev`. Open the PR against `dev`. Never against `main`.
- **A feature branch never touches the version.** No exceptions, including branches that
  add a new wire type the server is waiting on.

### Version bumps

- A bump happens **only** when the developer explicitly asks for one, or when they make it
  themselves by hand on `dev` immediately before a release.
- It is its own commit on `dev`, made right before `dev` is merged into `main` — not
  earlier, and not as part of any feature PR.

### Release

1. On `dev`: bump the version in `pyproject.toml`. That is the only place the package
   version is declared — the version strings in `README.md` belong to the `emode-install`
   examples and refer to the EMode executable, not to this package.
2. PR `dev` into `main` and merge it.
3. Tag **from `main`**: `git tag vX.Y.Z && git push origin vX.Y.Z`.
4. `.github/workflows/publish.yml` fires on the `v*` tag, builds with `uv build`, and
   publishes to PyPI over Trusted Publishing (OIDC — there is no API token anywhere).

Order matters in two ways:

- The workflow **refuses to publish when the tag and the packaged version disagree**, so
  the bump has to be committed before the tag is created.
- A tag-push workflow runs the file **as it exists at the tagged commit**, so the
  `dev` → `main` merge has to land before the tag.

### Why the rule is this strict

The steady state is `PyPI == main == dev`, all at the last published version. The version
only moves during the short window between the bump commit and the publish.

If you find the three out of step, don't renumber backwards to close the gap. Release the
version `dev` is already at; that restores the invariant in one step and rewrites nothing.

## Commands

```bash
# Install for development (editable, into the environment that consumes it)
pip install -e .

# Build the distribution the release workflow builds
uv build
```

### Tests

`tests/` holds this repo's own unit tests (the wire protocol, `SMatrix`, stdout
forwarding, wire types), which `.github/workflows/ci.yml` runs on every push and pull
request. The tests that exercise a real session live with the solver, because they
launch a real solver process and need a license checkout, which rules out running them
here or in this repo's CI.

So a change to anything that crosses the wire — a new or altered wire type, a change to
how one serializes — cannot be validated from inside this repository. Say so plainly in
the PR rather than implying it was tested, and have it exercised against the solver
before it is released.

### Layout: `emode` and the `emodeconnection` shim

The repository root is the `emode` distribution: the `emode/` package, plus the
`emode-install` and `emode-mcp` console scripts. There is no `emode` console script, because
the EMode installer's binary has that name. `packaging/emodeconnection` is a second
distribution, the old name: it depends on `emode`, re-exports it, and warns once on import.
Its `__init__` installs a meta path finder that resolves `emodeconnection.<name>` to the very
module `emode.<name>` (and `emodeconnection.emodeconnection` to `emode.emode`), so wire-type
tags, the registry and pickles are the same under both names. A class lives in `emode.*` only.
The socket greeting still starts with `emodeconnection/` because released EMode versions read
the client version after that prefix.

Tests import `emode`. `sh tests/run_under_old_name.sh` runs the same suite with imports spelled
`emodeconnection`, and `tests/test_shim.py` covers the shim itself. Tag `v<version>` publishes
`emode`, then `emodeconnection-v<version>` publishes the shim.

### Formatting

**This repo is not `ruff`-formatted, and must not be reformatted wholesale.** Running
`ruff format` over a file here rewrites it end to end and buries a real change in dozens
of lines of unrelated churn. Match the surrounding style by hand instead — and note that
other EMode repositories do gate on `ruff`, so do not carry that habit into this one.

`pyproject.toml` configures `pyright`, deliberately loosened (see `[tool.pyright]`).

## Architecture

### The client/server contract

The socket protocol is not JSON-RPC — there are no request IDs and no method/params
envelope. This side of it is `emodeclient.py`: `recv()`, `obj_hook`, and `reconstruct`.

**Any type that must cross the wire as a rich object — not a bare numpy array or plain
dict — has to be defined *here*** and registered with `@register_type` in `types.py`, so
its `__data_type__` tag round-trips through `reconstruct`. The solver keeps its own richer
internal representations and converts them into these shared wire types before returning
a result, so the types in this repo are deliberately simplified, read-only views: they
carry the data a caller needs and none of the machinery that produced it. `smatrix.py` is
the pattern to copy.

That has a consequence worth stating outright: **this repo defines the public surface.** A
result type cannot be added from the solver side alone — it has to land here first, and a
released version has to contain it before anything can depend on it. Adding one means
extending an existing module rather than inventing a new ad hoc serialization path.

### Version skew

A client and a solver of different releases have to keep working together, and each
rebuilds the other's wire types with its own copy of the classes. Several wire types are
`extra='forbid'`, so a field the receiving side does not know would refuse the whole
message. Four rules keep that from happening:

- **Send only what differs from the default.** `serialize` sends a wire type through
  `types.wire_dump`, its tag and the fields that differ from their defaults, at any depth.
  An older solver then reads any argument that leaves the newer options alone, and a
  default that changed (None for "the solver's choice") never reaches a side that cannot
  hold it. Only a registered wire type is pruned (`types.is_wire_type`), since only those
  are rebuilt on the other side with their own defaults. Any other tagged model is read
  there as a plain dict and keeps every field.
- **Refuse a new option before sending it.** `compat.py` records the first EMode release
  that reads each wire type and field added after EMode 1.0.6. When a call uses one,
  `EMode` asks the solver its version once a session (`version()`, which a solver older
  than 1.0.7 answers with an error) and raises `ArgumentError` naming the option and the
  version it needs. A test holds the tables to every type and field newer than the record
  in `tests/fixtures/wire`, so a new field or type needs an entry there, with the version
  of the first EMode release that reads it.
- **Read tolerantly.** `reconstruct` builds a wire type through `types.from_wire`, which
  drops fields this version does not know, and returns a type it does not know (or a
  value its class refuses) as an `UnreadWireType`. That is still a dict, but reading a
  missing attribute from it names the type and says to run
  `pip install -U emode`. An unknown error type is raised as an `EModeError`
  with the solver's message. A typo in a user's own constructor still
  raises, since only the wire path drops fields.
- **Never change a field's meaning in place.** A new behavior is a new field or a new
  value, with an entry in `compat.py`.

`tests/fixtures/wire` records what released clients send, what released solvers reply,
and the wire types each release knows, so `tests/test_version_skew.py` needs no old
checkout. Add a solver release's record there when it ships.

### Modules

- **`emode.py`** — the `EMode` class the user talks to; wraps every `EM_*` call.
- **`emodeclient.py`** — socket transport, `recv`, `obj_hook`, `reconstruct`.
- **`codec.py`** — the one definition of what crosses the wire, which the solver imports too: NumPy scalars, complex values and `__ndarray__` arrays. A value the wire cannot carry (a set included, whose order is not stable) raises `TypeError`, and a malformed array raises `EModeError`.
- **`compat.py`** — the first EMode release that reads each wire type and field added
  after 1.0.6, and the check that refuses a call an older EMode cannot read.
- **`types.py`** — `@register_type`, `__data_type__`, `wire_dump` and `from_wire`, the key-preserving result
  mappings (`WavelengthDict` keyed by wavelength, `Confinement` keyed by shape and mode
  index, `ModeDict` keyed by mode index), and the user-facing exception hierarchy (`EModeError`, `ArgumentError`, `ShapeError`, `FileError`, `LicenseError`,
  `EPHKeyError`, `NameError`). All EMode errors reach the user as one of these.
- **`port.py`** — `Port`, `Bounds`, `JunctionOverride`, `make_angled_facet_port`.
- **`nonlinear.py`** — chi(2) process wire types (`SHGProcess`, `SFGProcess`,
  `DFGProcess`) and their solver settings.
- **`smatrix.py`** — the read-only `SMatrix` view returned to callers.
- **`plot.py`** holds `PlotImage`, the figure a headless `plot()` returns. `EMode.call()`
  shows it inline in IPython.
- **`geometry.py`** — geometry primitives (`Path`, `Pose`) for section construction.
- **`free_space.py`** — client-side free-space field projection diagnostics.
- **`monitor.py`** — monitor wire types (`Monitor`, `PlaneField`, `BeamCoupling`): the
  field on a plane inside a circuit and its coupling to a beam.
- **`pulse.py`** — pulsed nonlinear solver wire types (`PulsedSource`, `PulsedProcess`,
  `Poling`, `PulseResponse`, `PulseMeasurement`, `PulseFit`, `RankReport`).
- **`optimize.py`** — optimizer and `evaluate()` wire types (`Parameter`, `Objective`,
  `Constraint`, `Evaluation`, `OptimizationResult`).
- **`eph_utils.py`, `file_utils.py`** — `.eph` simulation-file helpers.
- **`installer.py`** — the `emode-install` console script; downloads and installs the
  EMode executable.
- **`traceback_filter.py`** — hides internal wrapper/call/recv frames so a user's
  traceback points at their own script.
- **`constants.py`** — shared protocol constants.

## Style

- Wire types are **pydantic v2** models. Prefer `ConfigDict(frozen=True)` for anything
  used as a spec or a key — `Port` is frozen, and callers rely on that.
- Modern built-in type syntax (`x: int | None`, `list[str]`), never `typing.Optional`.
- Raise the `types.py` exceptions for anything the user should see; let internal errors
  propagate untouched.
- Keep docstrings proportional: a full one where the behavior is not obvious from the
  name, nothing at all on a trivial accessor.
