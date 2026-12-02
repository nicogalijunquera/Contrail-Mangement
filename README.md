# A350 contrail case study — starter project

This starter prepares the documented A350-900 cruise-flight case used in the
pycontrails "Run CoCiP over a flight" tutorial.

## Case definition (source-documented)
- Date: 2019-01-05
- Time: 01:19:45–04:00:21 UTC
- Aircraft type: A359 (Airbus A350-900)
- Waypoints: 162
- Cruise altitude: 36,000 ft (10,972.8 m)
- Coordinates span: approximately 55–61° N, 10–50° W

This is a cruise segment, not a complete origin-to-destination flight profile.

## 1. Obtain the source trajectory CSV

The pycontrails tutorial identifies its input as `data/flight-cocip.csv`, prepared
by Roger Teoh and associated with the study at
https://doi.org/10.5194/acp-22-10919-2022. The study describes the flight
trajectory data as commercially sensitive and available from NATS upon
reasonable request. This project does not distribute the flight CSV or
flight-derived outputs. Obtain an authorized copy and keep it local at:

    data/flight-cocip.csv

Tutorial:
https://py.contrails.org/notebooks/run-cocip-on-flight.html

Do not reconstruct missing rows from the five example rows shown in the docs.
Keep the original file unchanged and record its source/date in your project log.

## 2. Install Python dependencies

Use Python 3.11 or later. In a terminal opened in this folder:

    python -m venv .venv
    .venv\\Scripts\\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt

On macOS/Linux, activate with:
    source .venv/bin/activate

## 3. Validate and process the flight

    python process_flight.py

The script checks the expected columns, parses Unix UTC timestamps, converts
altitude from feet to metres, standardises column names, checks missing values
and duplicates, and writes:
- `outputs/a350_flight_clean.csv`
- `outputs/a350_flight_summary.txt`
- `outputs/a350_route.png`
- `outputs/a350_altitude.png`

## 4. Current scope and limitations

The project does not claim that the tutorial's CoCiP result has been
independently reproduced. CoCiP can use either local ERA5 files or, when
explicitly requested, retrieve and cache the required ERA5 fields from the
Copernicus Climate Data Store (CDS). A separate script creates simple
altitude-offset trajectory candidates. Those candidates do not calculate
aircraft performance, fuel use, contrail formation, or climate impact.

The Streamlit interface offers an upload mode and a no-upload route explorer.
Upload mode displays an interactive globe and uses historical ERA5 reanalysis
matched to the uploaded flight. Route explorer lets users choose from eight
airport examples, a departure time within the next seven days, and editable
A350 cruise assumptions; it builds a great-circle scenario and requests NOAA
GFS forecast fields through pycontrails. This generated route is not a real or
habitual airline flight path. It compares fixed-altitude alternatives only;
airway routing, climb/descent, wind-adjusted travel time, seasonal forecasts,
and operational constraints are not modelled. GFS integration is experimental
and may report unavailable forecast coverage rather than substitute weather.
The results view adds sampled forecast conditions to the 3D globe, a 2D view of
the generated track, an altitude-versus-distance profile for the five tested
levels, and colour-linked comparisons of CoCiP energy forcing, estimated fuel
change, and the simplified GWP-based net CO2e estimate with its ERF/RF
sensitivity interval. The five options share the same horizontal great-circle
track; they are altitude cases rather than lateral reroutes. Install the
current `requirements.txt`, including `platformdirs` for pycontrails forecast
caching. Failures identify the analysis stage and do not substitute weather.

Both modes can compare CoCiP energy forcing with direct fuel-combustion CO2
using OpenAP and a selected GWP20 or GWP100 horizon. Route explorer uses an
explicit generic A359 fuel estimate and a published ERF/RF sensitivity range.
This is a simplified research estimate, not a full climate-response
calculation. See `PROGRESS.md` for current implementation status and validation.

## Project website

The standalone, responsive research website is in `docs/index.html`. It is a
static project overview and visual companion; its architecture section maps
the interface, data paths, scientific modules and result assembly. Python
calculations remain in the Streamlit application and are not run by GitHub Pages. To publish it, open
the repository's Settings → Pages, choose **Deploy from a branch**, select
`main` and `/docs`, then save. GitHub Pages will publish the site at
`https://nicogalijunquera.github.io/Contrail-Mangement/`. The no-upload and
upload analyses continue to run in Streamlit Community Cloud.

## 5. Generate candidate altitude trajectories

After running `process_flight.py`, create a baseline and four candidate
trajectories using fixed offsets of +1,000 ft, -1,000 ft, +2,000 ft, and
-2,000 ft:

    .venv\Scripts\python.exe trajectory_scenarios.py

The script writes `outputs/a350_altitude_scenarios.csv`. It retains the
reference timestamps, horizontal positions, and other recorded flight values;
only altitude and scenario-identification columns change. The altitude offsets
are converted to metres for consistency with the cleaned flight data.

These are exploratory geometry-only scenarios, not validated flight plans.
Fuel-flow and other performance values remain copied from the reference
trajectory, so they cannot be used to calculate the fuel penalty or claim
operational feasibility. Contrail comparisons require the validated
atmospheric inputs described below.

## 6. Run the CoCiP baseline

For the original A350 case, pressure-level data must contain every hourly field
requested for the flight and contrail-age window. The previously used 11:00 UTC
interpolated NetCDF is no longer accepted in strict mode. To retrieve complete
hourly ERA5 fields from CDS, run:

    .venv\Scripts\python.exe run_cocip.py --download-weather

The script reads the GRIB files in chunks, selects radiation fields by their
valid UTC times, and lets CoCiP apply its ERA5 radiation time adjustment. It
does not modify the downloaded files. The baseline uses the tutorial's
`ConstantHumidityScaling(rhi_adj=0.98)` and 10-hour maximum contrail age.

The script writes:
- `outputs/a350_cocip_baseline_flight.csv`
- `outputs/a350_cocip_baseline_summary.txt`

Before using this option, create a CDS account, accept the terms for the ERA5
pressure-level and single-level datasets, and configure the CDS API locally as
described in the [official CDS API setup guide](https://cds.climate.copernicus.eu/how-to-api).
Do not share your API key or put it in this project. The default cache is
`%LOCALAPPDATA%\A350_Contrail_Starter\weather_cache`; use
`--weather-cache-dir` to choose another location. Requests are based on the
flight's time and a 15-degree buffered route bounding box. Existing cached
requests are reused. The summary records requested time coverage, request area,
and file paths. This fixed spatial buffer is a retrieval convenience, not a
guarantee that every long-lived, wind-advected contrail remains inside the
weather grid; inspect spatial coverage when interpreting results.

Automatic retrieval requests the six CoCiP pressure-level fields and two
radiation fields, including hourly pressure-level data. Complete local GRIB
files remain available as an offline option. Automatic ERA5 retrieval does not
supply missing aircraft-performance or emissions measurements.

For an offline run using the ERA5 snapshot included with this project, provide
both files explicitly:

    .venv\Scripts\python.exe run_cocip.py `
        --pressure-grib data\era5_pressure_9415882a683fe0a0262c.grib `
        --radiation-grib data\era5_radiation_72431e61ffbf05955ff8.grib

The included ERA5 files are selected pressure-level and single-level subsets
for this case, not the full global datasets. The CDS catalogue identifies both
datasets as CC BY 4.0. Please attribute them to the Copernicus Climate Change
Service (C3S) Climate Data Store (CDS):

- ERA5 hourly data on pressure levels, DOI:
  https://doi.org/10.24381/cds.bd0915c6
- ERA5 hourly data on single levels, DOI:
  https://doi.org/10.24381/cds.adbb2d47
- Licence: https://creativecommons.org/licenses/by/4.0/

This repository contains selected variables, times, and a route-area subset of
those datasets. ECMWF and the European Union do not endorse this project.

To run the same CoCiP setup for the baseline and four altitude-offset
trajectories generated in section 5, run:

    .venv\Scripts\python.exe run_cocip.py --scenarios

This writes `outputs/a350_cocip_altitude_scenarios.csv` and
`outputs/a350_cocip_scenario_summary.txt`. The comparison changes altitude only;
fuel-flow and other performance inputs remain copied from the original flight.
Use it to compare CoCiP outputs, not to infer the fuel penalty or operational
feasibility of an altitude change.

To compare the total CoCiP energy forcing (`ef`, in joules) for each scenario
with the baseline, run:

    .venv\Scripts\python.exe analyze_cocip_scenarios.py

This writes `outputs/a350_cocip_scenario_ef_summary.csv`, including waypoint
counts, total energy forcing, and percentage change from baseline. The script
requires complete finite `ef` values in every scenario; it does not silently
drop missing model outputs. This is a comparison of CoCiP model results, not a
fuel-penalty estimate or a complete net climate-benefit assessment.

To check whether the altitude comparison depends on the humidity-scaling
setting, run:

    .venv\Scripts\python.exe run_cocip.py --humidity-sensitivity

This evaluates all five altitude cases at `rhi_adj=0.97` (the installed
pycontrails default), `0.98` (the tutorial-style setting used above), and `1.00`
(no humidity adjustment). It writes the per-waypoint results to
`outputs/a350_cocip_humidity_sensitivity.csv`, and per-scenario energy-forcing
totals and changes from each setting's own baseline to
`outputs/a350_cocip_humidity_sensitivity_ef.csv`. This is a model-setting
sensitivity check, not a full measure of atmospheric uncertainty.

## 7. Run the interactive web app

The Streamlit app accepts one authorized flight CSV, validates it, displays
route and altitude plots, and runs CoCiP for the baseline and four fixed
altitude offsets. Results include a comparison chart and table of total
energy-forcing values and percentage changes from baseline, alongside the
per-waypoint model output. These are exploratory model comparisons, not a
fuel-penalty estimate, net climate-benefit assessment, or operational
recommendation. The app does not publish the A350 tutorial flight or its
existing flight-derived outputs. It does not estimate fuel; an explicit engine
variant is required by the project's fuel-model rules.

The results view shows separate availability cards for flight-data validation,
atmospheric compatibility, CoCiP completion, aircraft-performance analysis,
and net climate comparison. A completed CoCiP run does not imply that the fuel
or climate analyses were completed.

Run the app locally from the project folder:

    .venv\Scripts\python.exe -m streamlit run streamlit_app.py

Before using the analysis feature, configure private Streamlit secrets using
the structure shown in `.streamlit/secrets.toml.example`. Locally, copy that
file to `.streamlit/secrets.toml` and replace the placeholders. On Streamlit
Community Cloud, add the same TOML values in the app's private Secrets
settings. The CDS key and run password must never be committed or shared in
chat. The app passes the CDS settings to its CoCiP subprocess through
environment variables; `era5_download.py` also continues to support the
existing local `.cdsapirc` workflow.

The project's information page can be public, but analysis requires a shared
run password. Share it only with people you approve; it is not individual
sign-in or a guaranteed abuse-proof quota. The app limits uploads to 5 MB,
500 waypoints, 6 hours of flight data, and a buffered ERA5 area no larger than
80 degrees of longitude by 40 degrees of latitude. It permits one run attempt
per browser session and stops a run after 10 minutes. A new browser session
can reset the per-session limit, so do not distribute the run password publicly.

Uploaded data is sent to the hosting provider for processing. The app uses a
temporary working directory and does not save uploads to a permanent database;
temporary files are removed when a run ends. Results remain in the active app
session so the visitor can download them. Do not upload flight data without
permission to process it on the selected hosting service.

For Streamlit Community Cloud, select this repository and branch, set
`streamlit_app.py` as the app's main file, and enter the secrets in the
dashboard. Deployment and publishing are separate from committing the code:
the app is not live until it is deployed, and its CDS secrets must be entered
privately in the hosting dashboard.

## 8. Run the workflow for another flight

The command-line workflow accepts another flight without changing the source
code, provided its input data meet the expected schema and its ERA5 files cover
the whole requested period. This is configurable input support, not validation
of CoCiP or OpenAP accuracy for every aircraft.

`process_flight.py` currently accepts the same documented raw CSV columns as
the tutorial file in section 1. It does not infer unavailable fields or
translate arbitrary data-provider formats. For example, from PowerShell in the
project folder:

    .venv\Scripts\python.exe process_flight.py --input data\other_flight.csv --output-dir outputs --run-name flight2 --flight-id flight2

The cleaned flight can be used to create user-selected, non-zero cruise
altitude offsets (in feet):

    .venv\Scripts\python.exe trajectory_scenarios.py --input outputs\flight2_flight_clean.csv --output-dir outputs --run-name flight2 --offsets-ft 1000 -1000

Run CoCiP for a single flight by supplying its cleaned CSV and matching ERA5
pressure-level and radiation GRIB files:

    .venv\Scripts\python.exe run_cocip.py --flight-csv outputs\flight2_flight_clean.csv --pressure-grib data\flight2_pressure.grib --radiation-grib data\flight2_radiation.grib --output-dir outputs --run-name flight2

Or let the script retrieve and cache ERA5 for that flight:

    .venv\Scripts\python.exe run_cocip.py --flight-csv outputs\flight2_flight_clean.csv --download-weather --output-dir outputs --run-name flight2

To compare the baseline and altitude-offset trajectories instead, add the
scenario CSV:

    .venv\Scripts\python.exe run_cocip.py --scenarios --scenario-csv outputs\flight2_altitude_scenarios.csv --pressure-grib data\flight2_pressure.grib --radiation-grib data\flight2_radiation.grib --output-dir outputs --run-name flight2

The script derives the hourly weather interval from the selected flight and
maximum contrail age (10 hours by default). ERA5 pressure data must provide all
six required fields at every requested hour; radiation data must contain
complete `tsr` and `ttr` grids for the same valid hours. If required pressure
hours or radiation grids are missing, CoCiP stops with an explicit error.
Interpolation, extrapolation, and weather substitution are not applied in the
normal workflow. Automatic ERA5 retrieval is available only when
`--download-weather` is explicitly supplied. You may provide one local GRIB with
`--pressure-grib` or `--radiation-grib`; the runner uses that file and
downloads/caches the other dataset. Do not provide both manual GRIB paths with
`--download-weather`. The legacy `--interpolated-pressure` option is rejected;
an experimental approximation mode has not been implemented.

Runs stop with an explicit compatibility error if required flight fields,
weather variables, units, or requested time coverage are unavailable; missing
weather is not silently filled. Run summaries include atmosphere-specific compatibility notes and warnings,
including when upper pressure levels trigger pycontrails' documented
ISA-altitude limitation. File names and acquisition method are recorded, but
the provenance of manually supplied files is not independently verified.

Use `--rhi-adj` and `--max-contrail-age-hours` to change those model settings.
Output names use `--run-name`; existing files are protected unless
`--overwrite` is explicitly supplied. For example, the scenario summary and
OpenAP fuel estimate can be generated with:

    .venv\Scripts\python.exe analyze_cocip_scenarios.py --input outputs\flight2_cocip_altitude_scenarios.csv --output-dir outputs --run-name flight2
    .venv\Scripts\python.exe aircraft_performance.py --input outputs\flight2_cocip_altitude_scenarios.csv --output-dir outputs --run-name flight2

The fuel estimate requires an OpenAP-native aircraft type and an acceptable
engine profile. Its limitations described below remain applicable; dynamic
input support does not make the estimates aircraft-validated.

## Source and methodological note

The pycontrails tutorial uses `ConstantHumidityScaling(rhi_adj=0.98)` and a
10-hour maximum contrail age in its example. These are example model settings,
not measured properties of the flight. Record them if reproducing the example,
then test sensitivity rather than treating them as unquestionable defaults.

## Fuel-flow integration

`fuel_analysis.py` provides `integrate_fuel_burn_kg`, which integrates the
trajectory's fuel-flow rates using the actual timestamp spacing and the
trapezoidal rule. The result is a calculation from the fuel-flow values in the
source trajectory, not an independently measured fuel total. Run its tests with:

    .venv\Scripts\python.exe -m unittest discover -s tests

The same module provides `estimate_combustion_co2_kg`. Its default factor is
3.14967 kg CO2 per kg of fuel, converted from the UK Government's 2026 factor
of 3149.67 kg CO2 per tonne of aviation turbine fuel. This estimates direct
combustion CO2 only; it excludes upstream fuel emissions, other greenhouse
gases, and contrail climate effects. The factor can be overridden explicitly.
Running `process_flight.py` includes the integrated fuel and direct combustion
CO2 estimates in its text summary.

Source: [UK Government, Greenhouse gas reporting: conversion factors 2026](https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026),
flat-format workbook, "Factors by Category", "Aviation turbine fuel", tonnes,
"kg CO2e of CO2 per unit".

## Aircraft-specific scenario fuel estimates

`aircraft_performance.py` uses OpenAP to estimate en-route fuel flow from the
aircraft type, engine, mass, speed, altitude, vertical rate, acceleration, and
air temperature in each waypoint. It updates aircraft mass as estimated fuel is
burned and compares each candidate with its baseline. The script accepts another
scenario CSV with the same required flight-state columns:

    .venv\Scripts\python.exe aircraft_performance.py --input path\to\scenarios.csv

To see the aircraft types with native OpenAP performance profiles, run:

    .venv\Scripts\python.exe aircraft_performance.py --list-aircraft

For the A350-900, OpenAP provides an A359 airframe profile; its configured
default engine is the Trent XWB-84. This project requires `engine_type` to be
explicitly present in the input and does not select that default when the field
is missing. `process_flight.py` preserves a complete, single-valued optional
`engine_type` column when supplied; otherwise it marks OpenAP fuel estimation
unavailable. Its current fuel-model table has no A359-specific
fuel-flow curve, so OpenAP uses its generic curve scaled by the engine data.
The output labels this fallback; treat the result as a research estimate, not a
validated A350 fuel prediction. The source flight's fuel-flow column is used
only as a baseline comparison, not as the candidate scenarios' fuel use.
Review `baseline_model_error_pct` in the summary before interpreting scenario
deltas; agreement with the source input is a diagnostic, not independent
validation of the OpenAP estimate.
Fuel summaries also report component-specific limitations, including when the
input fuel-flow provenance is unknown, standard-atmosphere temperature is
assumed, or a fixed-altitude scenario omits climb/descent transition fuel. If
OpenAP has no native profile for an aircraft type, the estimator stops and
reports that limitation rather than silently substituting a proxy aircraft.
Fuel/CO2 analysis is separate from CoCiP, so an unavailable fuel estimate does
not prevent contrail modelling when its own inputs are compatible. Older fuel
outputs generated before explicit engine validation may reflect OpenAP's
implicit default engine and should be treated as preliminary.

The current altitude candidates represent steady cruise at fixed offsets; they
do not include the climb or descent needed to transition between cruise levels.
Add those transitions to the trajectory before interpreting the fuel difference
as a complete maneuver penalty.
