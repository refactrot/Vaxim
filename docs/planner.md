# Interactive planning

## Unified map and chat interface

Vaxim's local browser interface keeps the generated maps and the master-agent
conversation in one workspace. It includes the road-path builder, WebGL
renderer, and pinned browser assets needed for ABM animations; no separate
ASSIP-26 checkout is required.

Follow the [setup instructions](development.md#get-started) from the repository
root, then configure the services you use in `.env`.

| Setting | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Primary chat provider |
| `GEMINI_API_KEY` | Chat fallback and opt-in grounded outbreak research |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | Optional final chat fallback. The application defaults to `gpt-5-nano`. The template explicitly selects `gpt-6-luna` as an override. |
| `CENSUS_API_KEY` | Fresh county population data |
| `ICD_CLIENT_ID`, `ICD_CLIENT_SECRET` | Live WHO ICD-11 disease validation |
| `TAVILY_API_KEY`, `BRAVE_API_KEY`, `SERPER_API_KEY` | Optional search backends. DuckDuckGo search is available through `ddgs`. |

Model calls, downloads, and online basemaps require internet access. Vaxim
stores generated data, scenario state, and outputs locally.

The launcher binds only to `127.0.0.1:8765` and opens the default browser. The
right-hand chat accepts the same natural-language requests and slash commands
as the master terminal. It is collapsed on launch; generated Population,
Candidates, Routes, Animation, Uptake, and integrated ABM views appear in the
main workspace as they become available.

Browser messages, concise process summaries, and visualization availability
are saved with the active scenario under `.vaxim/scenarios`. Refreshing or
restarting restores the most recently active scenario. This is a local tool:
it has no hosted deployment, user accounts, or network authentication, so do
not expose its port beyond the local machine.

### Fast live demonstrations

Set `VAXIM_DEMO_CACHE=1` in `.env` before launching Vaxim to reuse complete,
same-geography population, plan-triangle, route, uptake, and paired infection
comparison artifacts from prior saved
scenarios. Reused outputs are explicitly identified as cached in the chat and
retain their original files; Vaxim does not present them as newly calculated.
Set it back to `0` (or remove it) to run every stage fresh.

Simulation reuse checks the population, behavior model, POIs, selected sites,
route schedule, daily capacities, duration, seeds, and simulator/configuration
versions. Missing or incompatible outputs run normally and become reusable
after they complete. Chat responses are generated live and are never cached.
Cached routes retain their original dates and any partial-routing status.
Reusable artifact metadata is retained separately from saved chats, so deleting
a chat does not discard matching cached results. This metadata excludes chat
history and AI replies.
In demo mode AI calls have a 24-second budget, short provider timeouts, and
bounded handling of token-quota resets; unavailable AI services still report
an unavailable response instead of claiming that work completed.

To index compatible legacy Riverside city outputs and verify the six-prompt
demonstration with real AI calls, run:

```console
python -m scripts.benchmark_riverside_demo --prepare --require-cached
```

The report is saved to `output/riverside_demo_benchmark.json` and fails if
the full sequence takes 300 seconds or more, starts a compute job, lacks the
requested outputs, or cannot obtain live AI responses. If required outputs
do not exist yet, omit `--require-cached` for a preparation run (which can
take longer), then repeat the timed cached check. The local `.env` must
contain `VAXIM_DEMO_CACHE=1` when launching the browser UI as well.
The default geography reply in this benchmark is the exact short answer `city`;
the check requires a live AI interpretation of that reply. Pending geography
answers use an explicit model schema rather than literal-answer matching. Use
`python -m scripts.evaluate_geography_clarification` to test repeated short
answers, paraphrases, negation and an unresolved question against the live model.

Population map reuse caches the population CSV and packed coordinates, agent
IDs and attributes under `data/.map_data`; it renders fresh HTML from the
current design instead of reusing saved map HTML. Missing map HTML never
invalidates a usable population dataset. The default street background loads
only visible tiles, and the viewer also offers terrain and local-street
backgrounds. Failed online tile requests fall back to local OSM roads without
displaying server-error images. Set `VAXIM_MAP_TILE_URL` to an empty value for
local-only population maps.

The candidate, route and uptake maps also embed these streets, so their
backgrounds do not depend on external raster-tile access. To repair older saved
maps without recomputing their results, run `python -m scripts.repair_map_basemaps`.

## Master-agent terminal

`vaxim.deployment` provides a user-directed, checkpointed terminal. The
**master agent** is the only user-facing agent: it dispatches the internal
research, data, optimization, routing, ABM, and results specialists needed to
answer the current user message. Specialists share one saved scenario and
artifact graph, but they never select a candidate, change a trade-off priority,
start unrelated work, or ask the user for preferences.

Run `vaxim-terminal` or `python run_deployment.py` from the repository root.
The module entry point is also available.

```console
python -m vaxim.deployment.terminal
```

Start a scenario, ask the master for work, inspect candidates, and make the
placement decision explicitly:

```console
vaxim> /new city="Hinds County" state=MS outbreak=measles
vaxim> /triangle triangle-request.json
vaxim> /jobs
vaxim> /show candidates
vaxim> /select triangle_05
vaxim> /route route-request.json
vaxim> /train-behavior behavior-request.json
vaxim> /simulate-uptake uptake-request.json
vaxim> Which selected sites have the highest simulated uptake under the current capacities?
```

Natural-language messages are dispatched once by the user-facing master to
permission-scoped intake/validation, research, data, optimization, routing,
ABM, or results/context specialists. The specialists use one scenario-aware
tool registry, so natural-language requests and slash commands share the same
prerequisite, authorization, active-job, candidate-selection, and persistence
rules. Long-running actions are always explicit managed jobs. Supply their typed JSON request file with
`/population`, `/mobility`, `/triangle`, `/route`, `/train-behavior`, or
`/simulate-uptake`, then inspect the job using `/jobs` or `/job <id>`. Scenario JSON and compact artifact
metadata are saved in `.vaxim/scenarios/`; raw populations, maps, and other
large outputs remain file artifacts and are not put in LLM prompts.

For example, `triangle-request.json` provides the county/state, synthetic
population, weekly trip-leg and POI CSV paths, output directory, and `k_min` /
`k_max`. The route and uptake request files must name explicit capacities; Vaxim
does not invent depot capacity or schedule availability.

The behavior trainer uses the synthetic population's `vaccinated` field as a
baseline propensity label. Because that field has no vaccination date or
provider/site outcome, uptake and depot/van-choice results are always labeled
**synthetic behavioral scenarios**, not observed behavioral forecasts.

### Bayesian uptake-proxy training

When observed vaccination data are unavailable, train the Bayesian synthetic
uptake proxy from the population's `vaccinated` field. It saves the model,
training report, and a provenance manifest under `training/artifacts` by
default:

```console
python training/train_vaccination_proxy.py --population data/Hinds_County_MS_synthetic_population.csv --output-dir training/artifacts/hinds_county_ms
```

Use the saved model only for synthetic site-capacity and access scenarios; it
is not observed uptake or a real-world forecast.

The terminal's placement tools operate on auditable inputs and never silently
choose a hospital, open a facility, or select a trade-off profile. `MasterAgent`,
`MasterTerminal`, `Scenario`, `ScenarioStore`, `MasterOperations`, and the typed
operation request models are the supported deployment API. Historical
`.vaxim/runs` records from the retired tool-calling workflow are intentionally
not migrated or resumed.

## Conversational planning and infection comparisons

The web planner uses the configured AI provider to distinguish questions from
requests to do work, interpret follow-up choices, and explain completed results.
A conversational turn does not create a failed workflow. Planning requests can
prepare available data immediately, pause for missing placement choices, and
resume routing and simulation after the user selects a candidate and fleet.
Geography changes invalidate dependent outputs, including their visible maps.
Provider failures are reported explicitly; they do not silently trigger a
keyword-based substitute workflow.

After routing a selected plan, ask about infection with and without that plan.
The comparison runs the real SEIRD engine over the same representative sample
of up to 1,000 people, the campaign duration, and five paired random seeds.
The no-plan arm retains existing vaccination status and removes the additional
campaign. The plan arm follows the route's scheduled daily doses, scaled to the
sample fraction with cumulative rounding. Reports include
final S/E/I/R/D counts, incident infection events, peak infectious counts and
infectious person-days, along with means, sample standard deviations and paired
differences. Explicit restart requests create a fresh experiment directory.
Each experiment saves input hashes, sampled IDs, seeds, resolved configuration,
replicate results, aggregate counts and an HTML comparison. These are synthetic
sample outcomes under the configured disease assumptions, not calibrated
population forecasts; vaccination protection is immediate in this model.

Run the offline conversation and experiment contracts with:

```console
python -m pytest tests/test_conversation_workflow.py tests/test_infection_comparison.py tests/test_autonomous_supervisor.py
```

For a separate live-provider intent check (requires configured credentials):

```console
python -m scripts.evaluate_conversation --live --delay 10 --output output/conversation_eval.json
```

The live report records provider calls and counts provider failures or offline
fallbacks as failures. It checks interpretation; browser execution is a separate
end-to-end check.

See [conversation and simulation verification](conversation-verification.md) for the earlier validation runs.
