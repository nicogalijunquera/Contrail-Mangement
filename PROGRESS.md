# A350 Contrail Research Project Progress

Last reviewed: 2 December 2026

## Current implementation status

- The Python project processes the documented A350-900 cruise-segment CSV format, validates required fields, and creates route and altitude summaries.
- `era5_download.py` plans and caches hourly ERA5 pressure-level and radiation requests. `run_cocip.py` supports local GRIB inputs and explicit CDS retrieval, validates required weather coverage, and runs a CoCiP baseline or fixed-altitude scenario comparison. Run summaries record Python, NumPy, pandas, and pycontrails versions plus SHA-256 hashes of the flight/scenario and ERA5 inputs.
- `trajectory_scenarios.py` creates geometry-only constant altitude offsets. It retains recorded timestamps and horizontal positions; it does not create climb/descent transitions or establish operational feasibility.
- `aircraft_performance.py` provides a separate OpenAP fuel estimate when aircraft, engine, and state inputs satisfy its checks. Its generic A359 fuel-curve fallback and missing transition fuel mean outputs remain assumption-dependent estimates.
- `analyze_cocip_scenarios.py` sums waypoint `ef` outputs and reports changes from baseline. This is model energy forcing, not a compatible CO2-equivalent climate balance.
- `streamlit_app.py` validates an uploaded flight, runs CoCiP for the baseline and fixed-offset scenarios, and exposes plots and downloadable model outputs. It now has an aerospace-themed landing hero, clearer upload and limits sections, consistent card/button styling, and separate availability cards for flight input, atmospheric data, CoCiP, aircraft performance, and net climate comparison. It does not run the OpenAP fuel analysis or combine fuel emissions and contrail impact.
- The MATLAB Monte Carlo model separates ISSR occurrence, forecast classification, contrail formation, persistence, and manoeuvre-triggered costs. Its inputs are explicitly illustrative and it is not coupled to the Python flight/weather workflow.
- The LaTeX report uses XeLaTeX, Arial, and BibLaTeX author-date citations. Its current chapters discuss the research context and proposed trade-offs; they do not yet document the Python workflow or report project-generated analysis results.

## Scientific assumptions and limits

- The A350 input is a cruise segment, not a complete origin-to-destination trajectory. The source CSV is not distributed; use only an authorized copy and preserve it unchanged.
- The included ERA5 GRIB files are selected subsets. Weather completeness is checked for requested times and fields, but provenance of manually supplied files is not independently established, and the fixed download buffer does not guarantee coverage of all advected contrails.
- CoCiP results depend on model settings, reanalysis inputs, and the pycontrails implementation. `rhi_adj` sensitivity is available, but it is not a complete atmospheric uncertainty analysis.
- Constant altitude offsets omit transition profiles and do not establish ATC clearance, aircraft limits, or fuel penalties.
- OpenAP outputs are model estimates, not measured aircraft performance. The A359 fallback curve and omitted climb/descent transitions need particular care in interpretation.
- CoCiP `ef` changes cannot be described as a net climate benefit without compatible climate metrics, time horizons, and a defensible additional-CO2 estimate.
- MATLAB scenario probabilities, fuel penalties, and avoided-impact distributions are placeholders, not empirical findings.

## Review priorities

### Three scientific weaknesses

1. The Python workflow does not calculate a net climate balance between avoided contrail impact and additional CO2 using one declared metric and time horizon.
2. The altitude candidates are fixed cruise offsets. They do not model climb/descent, localised avoidance, or operational constraints.
3. Uncertainty coverage is narrow: the current CoCiP sensitivity run varies humidity scaling but does not propagate weather, model, or aircraft-performance uncertainty.

### Three engineering improvements

1. Add a clear per-analysis compatibility and provenance report so atmospheric, CoCiP, and aircraft-performance availability are independently visible.
2. Develop and validate a modest trajectory-transition representation before using performance estimates to compare manoeuvres.
3. Improve reproducible run metadata and outputs, including software versions, model settings, source-file identifiers, and explicit unavailable/assumption-dependent analysis states.

### Three report improvements

1. Add a project methodology and implementation account that matches the Python and MATLAB work actually completed, followed by results only after reproducible runs are available.
2. Verify and resolve bibliography entries explicitly marked as candidates or incomplete; check duplicate entries and all in-text citation keys before submission.
3. Add clearly labelled figures generated from project outputs, with captions, in-text references, and provenance, rather than treating conceptual diagrams as measured results.

## Report and implementation discrepancies

- The report frames the central study as evaluating when vertical avoidance gives a net climate benefit, but the current Python workflow does not calculate that net benefit.
- The report describes fuel, time, performance, and uncertainty as central comparison factors; these are not yet integrated into the Streamlit scenario comparison.
- The MATLAB model explores the report's multi-stage uncertainty structure, but uses illustrative placeholders and is not evidence about the A350 case.
- Current report figures are contextual or conceptual; no figure in the report is identified as a result generated from the Python A350 workflow.

## Product direction: flight-level route decision support

This is a proposed direction, not implemented functionality. The intended product could let a user select a flight, inspect its observed route and destination, compare the habitual/baseline path with alternative paths under forecast weather, and review fuel, time, emissions, cost, and uncertainty trade-offs. If no alternative has a defensible climate advantage, the interface should make the time- and fuel-efficient option clear rather than inventing a contrail benefit.

The build-up should be staged:

1. Improve the current upload-based research dashboard, including the new analysis-availability cards, a consistent visual system, and route/weather views.
2. Add a retrospective route-comparison workflow using authorized flight tracks and matching historical weather. Keep observed segments distinct from reconstructed or modelled route portions.
3. Add a limited live-flight selection only after a flight-data provider, licence, costs, and retention rules are established. A real-time position feed does not necessarily include a filed route, full destination plan, engine variant, or complete fuel state.
4. Generate feasible remaining-route alternatives and compare fuel, CO2, time, and contrail outputs with uncertainty visible. Display a Pareto set or an explicitly selected objective; do not hide trade-offs in a single unexplained "best" score.
5. Treat the result as research decision support. A modelled alternative is not an ATC clearance or a certified instruction to alter a live aircraft.

Current data-access notes, checked 2 December 2026:

- Flightradar24 provides a separate live/historical API with subscription and credit-based access. Its public API documentation says scheduled flights are not exposed through the API and that accumulated API data has a 30-day retention limit. The website subscription and API subscription are distinct products. See the [FR24 API getting-started guide](https://fr24api.flightradar24.com/docs/getting-started), [FAQ](https://fr24api.flightradar24.com/docs/faq), and [endpoint overview](https://fr24api.flightradar24.com/docs/endpoints/overview).
- OpenSky provides ADS-B-derived traffic access, but coverage depends on its receiver network; its documentation describes regional coverage differences, aircraft-position gaps, rate limits, and research/commercial access conditions. It does not provide commercial airline schedules. See the [OpenSky FAQ](https://opensky-network.org/about/faq).
- The current weather path is ERA5 reanalysis for retrospective analysis. For a future-facing run, the meteorological source must be a forecast product with appropriate pressure-level humidity, winds, temperature, vertical motion, and radiation. CoCiP documents support for ECMWF and NCEP/GFS variable conventions; a forecast integration still needs validation against this project's exact inputs and model configuration. See the [CoCiP documentation](https://py.contrails.org/api/pycontrails.models.cocip.Cocip.html).
- A single "best path" requires an explicit decision rule. The app should expose the time/fuel/climate trade-off and data confidence; any monetised cost also needs defensible fuel-price and delay-cost inputs.

## Tests, validation, and report changes

- Fresh file and code review completed on 2 December 2026. The Streamlit results screen presents five separate availability cards; two tests cover completed and pre-run states. A Streamlit AppTest smoke run rendered without exceptions and reached the expected local missing-secrets message; authenticated results rendering was not exercised.
- Git status was checked with the installed Git executable: branch `main` tracks `origin/main`; the existing `AI_handoff.zip` is untracked. This review added the untracked `PROGRESS.md` file.
- Validation: `python -m unittest discover -s tests` completed successfully (65 tests); `git diff --check` reported no whitespace errors.
- No report text, references, figures, flight data, or ERA5 data were changed during this review.

## Next development priorities

1. Extend the visual system into the mission/results layout, then improve route and atmospheric views while keeping the existing calculations separate from presentation.
2. Scope a retrospective route comparison with authorized historical tracks and time-matched reanalysis before attempting a live feed.
3. Decide the climate metric/time horizon and decision rule only after reviewing the available CoCiP outputs, fuel estimates, and scientific sources; do not infer a net benefit from `ef` alone.
4. Select a live-flight data provider only after confirming access rights, coverage, credit/cost implications, and data-retention limits. Keep the existing untracked `AI_handoff.zip` untouched.
5. Update the report only when an implementation or verified result provides concrete material to document, preserving existing prose and reference conventions.
