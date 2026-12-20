# Conversation and simulation verification

Verified locally on September 29, 2026, using the configured live AI providers
and the browser at `http://127.0.0.1:8767/`.

## What changed

The supervisor previously treated an empty action list as a failed workflow.
Ordinary questions now use the conversational responder without creating a
failed run. Semantic intent separates explanations, hypothetical questions,
execution requests and pending setup answers. Responses use completed artifact
evidence, while saved work resumes after the user's missing choices arrive.
City/county scope and campaign duration persist across turns; changing geography
invalidates dependent maps. New output automatically opens its visualization.

With/without-plan questions can run a real matched SEIRD experiment. Both arms
use the same sampled agents, configuration and paired seeds. Existing vaccination
flags remain in both arms; the intervention adds the selected route's campaign.
Daily doses follow the route and are scaled to the sampled population. Explicit
restarts create new output directories. Reports retain means, standard deviations,
paired changes, input hashes, agent IDs, seeds and resolved configuration.

Provider failures remain explicit. Invalid primary-provider structured output
can use the secondary provider, and the secondary SDK no longer adds its own
five retries on top of Vaxim's retry layer. A completed infection experiment
still has a numerical fallback answer if prose generation fails.

## Executed checks

- 162 focused offline tests passed, covering conversation, resume, geography,
  model failure/failover, UI persistence, caches, routing/ABM integration and
  matched infection calculations. One dependency deprecation warning remains.
- The 27-case live intent batch passed 25 cases. The two remaining follow-up
  issues were addressed: omitted place names in scope answers and partial
  planning inputs without a redundant resume flag. The subsequent ten-case
  live follow-up batch passed all ten, with recorded real provider calls.
- Browser: purpose question; Hinds plan; switch to Riverside; city clarification;
  cached population; 1–6 locations, healthcare depots, 30 days and coverage;
  triangle 5 with two vans; full uptake simulation and demographic/site answer;
  with/without-plan infection question; explicit restart and numerical answer.
- Optimization completed in about four minutes. Routing plus full uptake and
  animation completed in about nine minutes. The route was partial, not fully
  demand-serving. The first infection response stalled during provider retries;
  completed outputs survived restart. The subsequent requested experiment and
  model-written answer completed in about six minutes, including provider delay.

## Observed infection experiment

The saved Riverside city scenario is `66a58b680d3448dfba5ad0f8493fda69`.
Two experiment directories contain matching results from five paired seeds,
1,000 agents per arm and 30 simulated days. The repeat preserved the same inputs
and seeds and reproduced the first experiment's summary.

| Metric | Without plan, mean (SD) | With plan, mean (SD) | Paired difference, mean (SD) |
| --- | ---: | ---: | ---: |
| New infection events | 67.8 (14.9) | 59.4 (9.9) | -8.4 (17.7) |
| Infectious person-days | 256.0 (48.7) | 228.0 (31.3) | -28.0 (53.4) |
| Peak infectious count | 25.2 (3.0) | 25.6 (4.9) | +0.4 (2.8) |

These are synthetic sample outcomes with substantial seed variability, not
disease-calibrated population predictions or guaranteed intervention effects.

Local evidence: `output/conversation_eval_verified.json`,
`output/conversation_eval_followups_verified.json`, the saved scenario and its
referenced artifacts, and `tmp/conversation-verification/infection-comparison.png`.
The live evaluator can be rerun with `python -m scripts.evaluate_conversation
--live --delay 10 --output output/conversation_eval.json`.

The tests establish the observed behavior, not a guarantee for every future
utterance or provider outage. The reported original 70% failure rate was not
independently measured.
