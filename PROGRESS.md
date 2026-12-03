# A350 Contrail Research Project Progress

Last reviewed: 2 December 2026

## Current implementation status

- The Python project processes the documented A350-900 cruise-segment CSV format, validates required fields, and creates route and altitude summaries.
- `era5_download.py` plans and caches hourly ERA5 pressure-level and radiation requests. `run_cocip.py` supports local GRIB inputs and explicit CDS retrieval, validates required weather coverage, and runs a CoCiP baseline or fixed-altitude scenario comparison. Run summaries record Python, NumPy, pandas, and pycontrails versions plus SHA-256 hashes of the flight/scenario and ERA5 inputs.
- `trajectory_scenarios.py` creates geometry-only constant altitude offsets. It retains recorded timestamps and horizontal positions; it does not create climb/descent transitions or establish operational feasibility.
- `aircraft_performance.py` provides a separate OpenAP fuel estimate when aircraft, engine, and state inputs satisfy its checks. Its generic A359 fuel-curve fallback and missing transition fuel mean outputs remain assumption-dependent estimates.
- `analyze_cocip_scenarios.py` sums waypoint `ef` outputs and reports changes from baseline. This is model energy forcing, not a compatible CO2-equivalent climate balance.
- `streamlit_app.py` offers both an upload workflow (ERA5 reanalysis) and a no-upload route explorer (experimental NOAA GFS forecast). It uses a Brunel-inspired navy/green/red theme, an interactive 3D globe, selectable sampled-weather charts, model-source labels, separate status cards, and research links. The route explorer generates great-circle cruise tracks for a curated set of airport pairs and compares baseline with fixed altitude offsets. It is limited to an A359 / Trent XWB-84 assumption set and a seven-day forecast window.
- `route_explorer.py` creates the no-upload airport-pair scenarios, estimates fuel with OpenAP, retrieves GFS through `GFSForecast`, evaluates CoCiP for five altitude cases, and calculates the selected GWP20/GWP100 comparison. The route geometry, nominal speed/mass/engine efficiency, and missing procedure constraints are explicitly presented as assumptions. The GFS-to-CoCiP path has not yet been validated with an end-to-end live forecast download.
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
- The no-upload track is a great-circle scenario, not an observed habitual flight or filed route. Its fixed-altitude alternatives are not lateral reroutes and do not include climb/descent, wind-adjusted time, or operational constraints.
- The route-explorer GFS-to-CoCiP path is experimental and not yet verified with a live end-to-end download. The upload path continues to use historical ERA5 reanalysis. No live-flight-provider feed or seasonal prediction is integrated.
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

1. Run one end-to-end GFS route-explorer forecast and verify weather coverage, engine/emissions mapping, CoCiP output columns, and climate aggregation before presenting results as verified.
2. Expand airport choices from the current curated examples; then develop weather-aware lateral options and a forecast-valid route/flight-time model.
3. Develop physically plausible climb/cruise/descent scenarios before interpreting OpenAP candidate fuel changes as a full maneuver penalty.
4. Add seasonal ERA5 climatology as a separately labelled mode if users need dates beyond forecast coverage; do not call climatology a prediction.
5. Scope actual-flight lookup only after provider access rights, cost, coverage and retention are established.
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

## 2 December 2026 no-upload route-explorer increment

- Added a start-mode selector. “Explore a route” is available without upload or CDS credentials; “Analyse my flight” retains the existing protected upload workflow.
- Route explorer includes eight airport examples, UTC departure date/time selection (up to seven days ahead), A359/Trent XWB-84, editable cruise altitude/TAS/mass/engine-efficiency assumptions, optional fuel price, and GWP horizon.
- Implemented spherical great-circle route generation, OpenAP fuel estimates, GFSForecast pressure/radiation retrieval at 1° grid, CoCiP baseline and four fixed-altitude cases, and scenario fuel/CO2/climate comparison. It explicitly warns that these are generated route scenarios, not actual airline routes; times omit wind and procedures.
- Limited validation due requested turnaround: route-generation and climate unit tests passed (5 tests); an OpenAP route fuel smoke check returned five scenario estimates; `py_compile` passed; Streamlit AppTest rendered the default no-upload mode with zero exceptions and no secret requirement.
- Not yet verified: actual public GFS download and end-to-end CoCiP run in the hosted environment. Forecast coverage or network errors stop the run; the app does not fall back to unrelated weather.

## 2 December 2026 application shell design increment

- Expanded the Brunel-inspired visual system beyond the hero and charts: layered pale green/blue page background, dark navy sidebar, translucent white card surfaces, more defined section headings, consistent form controls, file uploader, buttons, alerts, expanders, metrics and tables.
- Preserved the globe and scientific chart styling. These CSS adjustments affect presentation only; no model settings or results changed.
- Validation: `python -m unittest discover -s tests` passed (69 tests); Streamlit AppTest returned zero exceptions and the expected local missing-secrets notice; `py_compile` and `git diff --check` passed. No calculation or model files changed.

## 2 December 2026 route-explorer reliability and results increment

- Added `platformdirs>=3` to `requirements.txt`, resolving the missing pycontrails forecast-cache dependency. Installed platformdirs 4.14.9 in the local project virtual environment; deployment hosts must rebuild/reinstall requirements to receive it.
- Added stage-specific route-analysis errors for OpenAP fuel estimation, CoCiP emissions setup, GFS retrieval, CoCiP execution, and climate aggregation. Forecast datasets are closed when a partial GFS setup fails. The app clears stale results before a new run and displays unexpected exception details in a diagnostic expander.
- Added a colour-coded 2D great-circle route, a five-option altitude-versus-distance profile, sampled forecast weather in the globe hover labels and saturation legend, and comparative charts for CoCiP energy forcing, fuel change, and net CO2e with the ERF/RF interval. The interface states that these cases share horizontal geometry and are not lateral route alternatives.
- Validation: `py_compile` completed successfully; route-builder and climate tests passed (5 tests). Full forecast retrieval, CoCiP evaluation, and browser-level globe rendering remain unverified; no forecast result is represented as verified.
- Follow-up fix from a live route attempt: NOAA GFS rejected the requested 175 hPa pressure level, which is absent from its supported-level list. Removed 175 hPa and centralized the supported route-explorer levels as 300, 250, 200 and 150 hPa. A regression test checks the requested set. This addresses the reported request-configuration error; full GFS download and CoCiP run still need verification.
- Follow-up fix from a second live route attempt: changed the runtime dependency to `pycontrails[gfs]`, which includes the forecast access stack (`s3fs`, `netCDF4`, `eccodes`, `cfgrib`, `platformdirs`, and `tqdm`). Added a preflight check that reports all missing GFS modules together with the reinstall instruction. Installed the GFS extra locally; a live weather retrieval is still needed to establish end-to-end operation.
- Follow-up fix from a route run with zero baseline CoCiP energy forcing: scenario aggregation now retains absolute changes and marks percentage changes undefined (`NaN`) instead of aborting. The route UI displays `n/a` for those percentages and explains that the absolute forcing/fuel/climate comparison remains available. Added tests for the summary-to-climate handoff and UI display. This avoids a misleading divide-by-zero or fabricated percentage.
- Updated the globe to map RHi continuously over a labelled 70–150% colour scale and added drag/zoom instructions plus a reset-view control. Applied Streamlit's native theme settings with Brunel-inspired colours, Source Sans body text, and Source Serif headings. Added a compact project information panel with report-verified author credit, key literature/data/software references, and an AI-use acknowledgement. Styling follows Streamlit's official theming and layout guidance; no external font download was added.
- Began a standalone GitHub Pages companion at `docs/index.html` after the user asked for a more flexible website design. It presents the research, workflows, limitations, references and credits with a responsive aerospace visual system; the globe artwork is explicitly labelled illustrative and contains no fabricated weather/result data. Python calculation workflows remain in Streamlit. GitHub Pages is not enabled from this workspace, so the repo Settings → Pages source needs to be set to `main` / `/docs` before the page is public.
- Applied the new site's visual direction to the actual Streamlit app: expanded the hero with an inline atmosphere/globe schematic, added distinct route/upload workflow cards before the functional selector, and clarified the route setup as a mission-planning step. Existing Python analysis functions and both workflow selections remain the active app paths.

## 2 December 2026 globe and hero visual refinement

- Added a layered, softly animated contrail to the opening globe illustration; reduced-motion preferences disable the animation.
- Reframed the results globe as a centered square viewport, sizing the 3D renderer to its container and observing resizes. Added an expanded Streamlit dialog for both uploaded and generated-route results, plus an in-globe fullscreen control when the hosting browser permits it.
- The globe camera now uses a circular longitude mean so routes crossing the antimeridian are centered correctly.
- Added a restrained Brunel University London text signature and link to the GitHub Pages footer. The official crest/logo was not copied: Brunel's published terms require permission for reproduction in student reports and other materials. An approved logo can replace the typographic signature once permission is available.
- No flight, weather, CoCiP, OpenAP or climate calculations changed. `FrontImage.png` and `AI_handoff.zip` remain user-provided untracked files and were not included in project changes.
- Validation: Python compilation passed; all 13 focused Streamlit app tests passed; `git diff --check` passed. Browser-level WebGL/fullscreen behavior is not verified in this workspace.

## 2 December 2026 guided workflow and architecture explanation

- Replaced the landing-page radio selector and workflow descriptions with two clear starting actions: generated-route exploration or authorized flight upload. The initial view no longer exposes setup controls or the references expander.
- Added a three-step visual progress chain (choose analysis, configure, compare results). Each workflow opens its configuration in a dedicated step-two expander; a successful run advances to a focused step-three results view with setup collapsed. Users can return to the workflow choice.
- Added an architecture section to `docs/index.html` showing the interface, data/trajectory inputs, science models and climate assessment modules, plus separate ERA5 upload and NOAA GFS scenario paths. The page states key model and operational boundaries.
- No scientific calculations or model parameters changed. The LaTeX report was not changed because this increment updates presentation and architecture documentation only.
- Validation: `py_compile` passed; all 13 focused Streamlit app tests passed; AppTest rendered both workflow selections and the route setup with zero exceptions (20-second timeout); the architecture HTML parsed and its navigation/app-instructions link were checked; `git diff --check` passed. Full route-model execution and hosted browser rendering were not part of this UI change.

## 2 December 2026 globe contrast adjustment

- Changed the globe's RHi waypoint scale from ocean-like blue/teal shades to a warm yellow-orange-coral-magenta-white ramp and matched the legend gradient to the modelled marker colours. Increased marker size and altitude slightly for visibility.
- Visual-only change; no weather values, RHi thresholds, or analysis calculations changed.
- Validation: focused Streamlit app tests and Python compilation passed; browser rendering was not checked here.

## 2 December 2026 project-site red visual theme

- Reworked the GitHub Pages palette from navy/blue and teal to a burgundy/red and warm blush system across the hero, globe, navigation accents, dark sections and diagrams.
- Added six original inline SVG orbiting illustrations around the hero Earth: three aircraft and three satellites, each moving on elliptical paths at different rates. No external images or third-party logos were added.
- The orbit animation is hidden when the visitor requests reduced motion. Research descriptions, calculations and result claims are unchanged.
- Validation: HTML parser accepted the page; a structural check found exactly three plane and three satellite motion groups, confirmed reduced-motion handling and red theme tokens; `git diff --check` passed. No browser-level visual preview was available in this workspace.

## 2 December 2026 orbital depth and contrail states

- Split the hero orbital vehicles into synchronized rear/front SVG layers so aircraft and satellites disappear behind the Earth and reappear in front. Per-page/per-session random orbit phases and speeds prevent synchronized motion.
- Replaced the simple plane glyph with a swept-wing planform silhouette. Two flights leave low-opacity persistent contrail-cirrus arcs; a third has a short wake that fades. The same illustrative animation is now included in the Streamlit app's hero globe.
- Both interfaces label the trails as illustrative; they are not CoCiP outputs or atmospheric predictions. Reduced-motion preferences suppress the decorative orbit animation.
- Validation: `py_compile` passed; all 13 focused Streamlit app tests passed; AppTest rendered the app landing and route setup with zero exceptions; app orbit-layer checks and page HTML parsing confirmed three aircraft and three satellites per layer, two persistent cloud arcs, randomized motion and the reduced-motion setting; `git diff --check` passed. No browser-level SVG animation preview was available in this workspace.

## 3 December 2026 curved aircraft wakes

- Bent the animated short and persistent aircraft wakes in both the GitHub Pages hero globe and the Streamlit app so they visibly curve behind each aircraft along its orbit. This is a visual illustration only; atmospheric and CoCiP calculations are unchanged.
- Validation: confirmed the new curved SVG path data is present in both interfaces; `git diff --check` passed. No browser animation preview was run.
