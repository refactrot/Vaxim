# Bundled ASSIP-26 visualization components

This directory contains the ASSIP-26 temporal road-path builder and WebGL
renderer used by `vaxim.abm.visualization`. They are bundled here so Vaxim does
not require a separate ASSIP-26 checkout or an `ASSIP_26_ROOT` setting.

The files `generate_agent_paths_fast.py`, `render_tick_webgl.py`, and
`_project_paths.py` were copied from the ASSIP-26 repository. The renderer was
adapted only to use a Windows-safe CSV field-size limit when imported as part
of Vaxim.

The `vendor` directory contains the pinned browser distributions used by the
renderer:

- MapLibre GL JS 4.7.1 (BSD 3-Clause)
- deck.gl 8.9.36 (MIT)

Their upstream names, versions, and licenses are recorded here; MapLibre also
retains its embedded license header. Generated maps copy these assets beside
the HTML output, so they do not require a browser JavaScript CDN at startup.
