# Vaxim: Integrating Agentic AI with Agent-Based Models for Mobile Vaccination Allocation

<p align="center">
  <a href="docs/media/teaser.mp4"><img src="docs/media/teaser.gif" alt="Animated Vaxim teaser showing site selection, van routes, and simulated vaccination uptake" width="720"></a>
</p>

<p align="center">
  <a href="https://www.youtube.com/watch?v=hg627re2K2Y">Watch the full film</a> · Read the paper (under publication)
</p>

**First Place, Track B — [ACM SIGSPATIAL OASIS 2026](https://rsvp.withgoogle.com/events/oasis-2026/)**

## Where should a vaccination van stop?

With a limited fleet, every stop affects who can get vaccinated close to home or along a trip they already make. Vaxim gives public-health planners a map and a chat interface to compare county-level plans for routine travel coverage, access in medically underserved areas, and available resources. Planners select a plan, then see its van routes and simulated vaccination uptake.

## How it works

A ReAct-style AI Agent coordinates specialist tools and saves their outputs to the current scenario through natural-language interactions with the user.

1. **Build a synthetic county population.** Census data inform resident profiles, and National Household Travel Survey patterns guide simulated trips to workplaces and other destinations mapped in OpenStreetMap.
2. **Compare sites and schedule vans.** A CP-SAT optimizer looks for stops near places residents already visit, while spatial clustering identifies stops near homes in federally designated Medically Underserved Areas. Once the planner selects a site plan, Vaxim schedules the vans within the specified capacity limits.
3. **Simulate uptake.** An agent-based model estimates who might get vaccinated and which sites they might visit. Planners can inspect those estimates on a map.

## Results

| Evaluation | Finding |
| --- | --- |
| Site placement in King, Cook, Hinds, and Catron counties | Compared with existing healthcare sites alone, the radius needed to reach 95% of synthetic residents fell by **49.9%** on average when adding five coverage-targeted stops and **43.3%** when adding five underserved-area stops. |
| Uptake validation in Philadelphia County | Simulated one-dose vaccination rates had a mean absolute error of **11.97 percentage points** against observed rates across **357 census tracts**. |
| AI request routing | Vaxim selected the expected specialist and authorized the expected action for **90 of 100** labeled prompts. |

## Run or reproduce

Use Python 3.12 to [install and launch Vaxim](docs/development.md#get-started). The [planner guide](docs/planner.md) walks through a scenario. The [evaluation notebooks](evaluation/) cover site placement, uptake validation, and AI request routing. See the [reproducibility guide](docs/development.md#tests-and-evaluation-notebooks) for notebook setup.

## Future work

Calibrate vaccination decisions with survey data, quantify uncertainty in simulated uptake, and test how the approach scales across counties and transfers outside the United States.

## Citation

Victoria W. Zhang, Emma Von Hoene, and Taylor Anderson. 2026. *Integrating Agentic AI with Agent-Based Models for Mobile Vaccination Allocation*. In *The 1st ACM SIGSPATIAL Student Challenge on Open Agents with Spatial Intelligence for Social Good (OASIS ’26)*, November 03–06, 2026, Riverside, CA, USA. ACM, New York, NY, USA, 4 pages. [doi:10.1145/3849739.3856756](https://doi.org/10.1145/3849739.3856756)

## License

Vaxim's original code is available under the [MIT License](LICENSE). Bundled third-party components retain their upstream terms. See the [renderer and browser asset notes](vaxim/abm/_vendor/assip26/README.md).
