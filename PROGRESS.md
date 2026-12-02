# A350 Contrail Research Project Progress

Last reviewed: 2 December 2026

## Current implementation status

- The Python project processes the documented A350-900 cruise-segment CSV format, validates required fields, and creates route and altitude summaries.
- `era5_download.py` plans and caches hourly ERA5 pressure-level and radiation requests. `run_cocip.py` supports local GRIB inputs and explicit CDS retrieval, validates required weather coverage, and runs a CoCiP baseline or fixed-altitude scenario comparison. Run summaries record Python, NumPy, pandas, and pycontrails versions plus SHA-256 hashes of the flight/scenario and ERA5 inputs.
- `trajectory_scenarios.py` creates geometry-only constant altitude offsets. It retains recorded timestamps and horizontal positions; it does not create climb/descent transitions or establish operational feasibility.
- `aircraft_performance.py` provides a separate OpenAP fuel estimate when aircraft, engine, and state inputs satisfy its checks. Its generic A359 fuel-curve fallback and missing transition fuel mean outputs remain assumption-dependent estimates.
- `analyze_cocip_scenarios.py` sums waypoint `ef` outputs and reports changes from baseline. This is model energy forcing, not a compatible CO2-equivalent climate balance.
- `streamlit_app.py` validates an uploaded flight, runs CoCiP for the baseline and fixed-offset scenarios, and exposes downloadable model outputs. The interface uses a Brunel-inspired navy, green and red palette, a 3D interactive globe, a selectable chart of CoCiP-sampled ERA5 temperature, relative humidity over ice and wind when available, separate analysis status cards, and project research sources. With an explicitly selected supported engine it runs OpenAP estimates and a simplified GWP20/GWP100 energy-forcing comparison against direct combustion CO2. Forecast weather is not integrated; the app uses ERA5 reanalysis.
- `climate_assessment.py` converts signed CoCiP energy-forcing differences to a simplified GWP-style CO2-equivalent estimate using Teoh et al. (2024), alongside OpenAP fuel-derived direct CO2 and an ERF/RF interval of 0.21–0.59 around the published central value 0.42. This is not a full climate-response model and does not propagate meteorological, CoCiP or aircraft-performance uncertainty.
- The MATLAB Monte Carlo model separates ISSR occurrence, forecast classification, contrail formation, persistence, and manoeuvre-triggered costs. Its inputs are explicitly illustrative and it is not coupled to the Python flight/weather workflow.
- The LaTeX report uses XeLaTeX, Arial, and BibLaTeX author-date citations. Its current chapters discuss the research context and proposed trade-offs; they do not yet document the Python workflow or report project-generated analysis results.

## Scientific assumptions and limits

- The A350 input is a cruise segment, not a complete origin-to-destination trajectory. The source CSV is not distributed; use only an authorized copy and preserve it unchanged.
- The included ERA5 GRIB files are selected subsets. Weather completeness is checked for requested times and fields, but provenance of manually supplied files is not independently established, and the fixed download buffer does not guarantee coverage of all advected contrails.
- CoCiP results depend on model settings, reanalysis inputs, and the pycontrails implementation. `rhi_adj` sensitivity is available, but it is not a complete atmospheric uncertainty analysis.
- Constant altitude offsets omit transition profiles and do not establish ATC clearance, aircraft limits, or fuel penalties.
- OpenAP outputs are model estimates, not measured aircraft performance. The A359 fallback curve and omitted climb/descent transitions need particular care in interpretation.
- The app's CoCiP/OpenAP climate comparison uses a declared GWP20 or GWP100 horizon and an explicit engine, but remains a simplified energy-forcing estimate; fixed altitude offsets omit transition fuel and uncertainties beyond ERF/RF are not propagated.
- ERA5 is retrospective reanalysis, not current forecast weather. The app does not yet retrieve live flights, forecast GFS, compute route alternatives, estimate elapsed-time changes, or monetize fuel/delay costs.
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

1. Integrate a forecast weather source compatible with CoCiP (e.g. GFS) and display forecast valid times separately from historical ERA5; validate time coverage and fields before computing.
2. Extend the waypoint weather layer into a spatial atmospheric cross-section and add contrail-segment visualization while retaining the distinction between waypoint EF, formation and persistence.
3. Develop physically plausible climb/cruise/descent scenarios before interpreting OpenAP candidate fuel changes as a maneuver penalty.
4. Scope retrospective route alternatives and then live-flight access only after provider access rights, costs, coverage and retention rules are established.
5. Update the LaTeX methodology and limitations when the GWP comparison has been reviewed and the implementation is stable; preserve existing prose and reference conventions.

## 2 December 2026 dashboard increment

- Implemented a Brunel-inspired navy/green/red theme without reproducing the university crest/logo; added an interactive map of the uploaded cruise track with time/altitude tooltips.
- Added explicit supported-engine selection for OpenAP and GWP20/GWP100 selection. No engine is inferred. When the performance estimate passes, app results include fuel delta, direct combustion CO2, avoided contrail CO2e, net CO2e change, and a central estimate plus ERF/RF sensitivity bounds.
- The conversion follows Teoh et al. (2024), equations 11–12: multiply the CoCiP RF-based energy forcing by ERF/RF (central 0.42; sensitivity 0.21–0.59), then divide by horizon-specific CO2 energy forcing. The result is labelled a simplified estimate, not a definitive per-flight climate response.
- Added source links in the app for Teoh et al. (2024), Borella et al. (2024), CoCiP documentation, and ECMWF ERA5 documentation. No report prose or bibliography was edited in this increment.
- Tests: `python -m unittest discover -s tests` passed (69 tests); Streamlit AppTest reached the expected missing-host-secrets message with zero exceptions; Python compilation and `git diff --check` passed.
- Remaining limitation: weather displayed/used by this workflow is ERA5 reanalysis aligned with the uploaded historical timestamps. It is not a current forecast, and the app does not yet offer flight lookup or route optimization.

## 2 December 2026 globe/weather design increment

- Replaced the flat map with an interactive 3D globe. The route is animated in Brunel red; modelled waypoints are coloured by sampled RHi saturation and display time, temperature, RHi and CoCiP EF on hover.
- Enabled CoCiP verbose waypoint outputs so the interface can chart ambient temperature, RHi and wind sampled at the baseline waypoints. These are model-interpolated ERA5 values, not independently observed measurements and not a live forecast.
- A weather layer is shown only when the corresponding model output fields exist; otherwise the interface reports the unavailable data explicitly.
- Globe rendering uses the pinned globe.gl 2.46.2 browser bundle and its referenced textures from jsDelivr. The viewer therefore requires the user's browser to reach that CDN; no image or map asset was copied into the repository.
- Added a test for route and sampled-weather fields in the globe component. Full suite passed (69 tests); Streamlit AppTest returned zero exceptions and the expected local missing-secrets notice; `py_compile` and `git diff --check` passed. No live CDS run or browser-level WebGL rendering was available in this validation environment.

## 2 December 2026 application shell design increment

- Expanded the Brunel-inspired visual system beyond the hero and charts: layered pale green/blue page background, dark navy sidebar, translucent white card surfaces, more defined section headings, consistent form controls, file uploader, buttons, alerts, expanders, metrics and tables.
- Preserved the globe and scientific chart styling. These CSS adjustments affect presentation only; no model settings or results changed.
- Validation: `python -m unittest discover -s tests` passed (69 tests); Streamlit AppTest returned zero exceptions and the expected local missing-secrets notice; `py_compile` and `git diff --check` passed. No calculation or model files changed.
