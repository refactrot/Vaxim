# Development and reproducibility

## Get started

Install 64-bit Python 3.12 and Git. Run the commands for your operating system
from the repository root.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

### macOS or Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
test -e .env || cp .env.example .env
```

Set a Groq API key for chat and a Census API key for fresh population data in
`.env` before using these services. The [environment template](../.env.example)
and [planner guide](planner.md) list available settings.

Launch the workspace with `.\.venv\Scripts\python.exe run_vaxim_ui.py` on Windows
or `.venv/bin/python run_vaxim_ui.py` on macOS or Linux. The browser opens at
`http://127.0.0.1:8765`.

The guides use `python` from the installed environment. Activate the
environment or use the full path to its Python executable. In Windows
PowerShell, enter examples that use `\` for line continuation as single
commands.

## Tests and evaluation notebooks

Run the commands from the repository root using the
[project environment](#get-started).

```console
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest
```

Open the notebooks in `evaluation/` with a notebook-capable editor and select
this environment's Python kernel. Read each notebook's configuration before
running: county data and saved artifacts are generated locally, and some
notebooks call live data/model providers. The notebooks are not offline tests.

The test suite uses temporary fixtures and requires no live provider calls.
The manual Groq check is `python scripts/groq_smoke.py`; it requires a configured
API key and makes a real model request.

## Installation and reproducibility

`pyproject.toml` supports editable installs and wheels on Python 3.12. Installing
the package also provides `vaxim-ui`, `vaxim-terminal`, `vaxim-download`,
`vaxim-population`, and `vaxim-route` commands. UI images, ABM configuration, and the bundled
renderer assets are included in the wheel. Relative data/output paths are
resolved from your working directory.

`requirements.txt` contains runtime version ranges. `requirements-dev.txt`
installs the editable package with its `dev` extra for tests and notebooks.
[requirements-lock-windows-py312.txt](../requirements-lock-windows-py312.txt) records
the tested Windows/Python 3.12 dependency versions, including transitive,
development, and build dependencies. It is a platform-specific version snapshot,
not a cross-platform or hash-verified lockfile. For that environment:

```console
python -m pip install -r requirements-lock-windows-py312.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest
```

After an intentional dependency update, regenerate the snapshot using:

```console
python scripts/snapshot_requirements.py --output requirements-lock-windows-py312.txt
```

Retain inputs, seeds, configuration, and outputs alongside the environment
snapshot for research reproducibility. New training artifacts stay local under
`training/artifacts/`; they are no longer tracked in Git.

See [architecture](architecture.md) for module ownership and supported
compatibility imports.

Use the [population and mobility guide](population-and-mobility.md) to prepare
scenario inputs and the [placement and routing guide](placement-and-routing.md)
to compare sites and schedule vans from the command line.

See [the September 2026 repository review](repository-review.md) for the earlier cleanup and validation results.
