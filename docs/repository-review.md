# Repository cleanup completed

Completed 2026-09-03 following the repository review. Existing research inputs,
scenario state, outputs, and trained model files were preserved.

| Review finding | Resolution |
| --- | --- |
| Tests hidden by `.gitignore` | Removed the blanket test exclusion. Retained active regression tests as source; no commit was created. |
| Historical tests import removed modules | Removed `test_deployment_tools.py` and `test_plan_map.py`. Current runtime, placement, and route-map tests cover the supported APIs. |
| Campaign-inventory tests exercise a retired stub | Removed `test_vaccination_optimizer.py`, the `optimize_vaccination` stub, `CampaignInput`, and the nonfunctional `production_optimizer` adapter/export. |
| Launchers run files under `tests/` | Added `--output` to the population CLI; launchers use package modules. Removed `tests/pop_gen.py`; moved the manual Groq check to `scripts/groq_smoke.py`. |
| Downloader CLI calls a removed inventory API | Replaced it with county population-input acquisition and explicit refresh options. |
| Full pipeline downloads only tract geometry | It now acquires all required population inputs before generating the population. |
| Bulk acquisition clears other counties' caches | Removed directory clearing. Cached runs reuse files; refresh replaces requested source files only. Added cache-preservation regression tests for both modes. |
| Tracked generated models contain machine paths | Removed three training JSON files from Git tracking while retaining the actual local files. New artifacts are ignored. |
| Oversized modules mix responsibilities | Extracted source-specific downloader and population stages, optimizer spatial inputs, agent contracts/intent helpers, and renderer implementations. Supported class and function import paths remain available. |
| Rendering ownership is unclear | Renderers now live under `vaxim/visualization/`, with compatibility exports in `deployment/visualizations.py`. Tick animation remains in `abm/visualization.py`. See `architecture.md`. |
| Hard-coded launcher scenarios and dates | Need-based and integrated launchers require explicit input paths; routing requires a campaign date. All launchers anchor to the repository directory. |
| No package metadata or environment snapshot | Added `pyproject.toml`, executable entry points, package assets, development extras, a Windows/Python 3.12 dependency snapshot, and a regeneration script. |
| Branding assets are outside the package | Moved the three images into `deployment/ui/`; the asset endpoint now serves them from the installed package. |
| Root test/cache clutter | Removed eight historical scratch-test directories and disposable Python/pytest caches. Preserved paper previews under ignored `data/reference_material/paper_previews/`. |
| Tests depend on live services, local caches, or obsolete labels | Replaced external inputs with fixtures where appropriate, updated stale UI-label assertions, and corrected the route test's global Matplotlib stubs. |
| Installed validation looks for cache beside source code | County-cache fallback now uses the working directory and compares filenames without case sensitivity. |

The pre-existing deletion of `evaluation/render_philadelphia_uptake_maps.py`
remains intact; its maintained renderer is in the visualization package.
No source commits were made. Removing tracked training artifacts is staged in
Git so their files can remain available locally without being tracked.

## Verification

- Full suite: **159 passed**, including a run from an empty working directory
  without this checkout's county data. Four third-party deprecation warnings
  remain (Starlette HTTP client and OR-Tools bindings).
- Added regression coverage proves `download_all()` preserves another county's
  files whether `overwrite` is false or true.
- Built the installable wheel with packaged UI, branding, configuration, and
  renderer assets. Installed-copy smoke checks run outside the checkout with
  imports forced to the installed copy; UI/asset HTTP endpoints return 200.
- Runtime/development version ranges match the installed dependencies;
  `pip check` passes. The version snapshot includes the 109-package runtime,
  development, and build dependency closure for Windows/Python 3.12.
- CLI help, README relative links, and whitespace checks passed. All seven
  Windows launchers return usage help when required arguments are missing.

Wheel checks used the current environment's third-party dependencies, not a
fresh download of the entire dependency stack. Full network-backed county jobs,
notebooks, and other operating systems were not executed in this cleanup.
The Windows dependency snapshot pins versions, not artifact hashes.
