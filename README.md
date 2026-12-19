# gradpop — Global ReAnalyses Download and POst-Process

Download global reanalyses for a fixed regional box and post-process them to a
common archive format (ERA5 conventions), as driver data for a foundation model
that retrieves very local information over Norway / the MEPS domain.

Datasets:

| dataset | status | sub-package |
|---|---|---|
| ERA5 (Copernicus CDS) | archive complete 1940-01 … 2026-11 (user senorge2); downloader and check | `gradpop.era5` |
| NOAA-CIRES-DOE 20CRv3 (NOAA PSL) | archive complete 1836–2015, ensemble mean (user klinogrid); downloader, check, archive QC | `gradpop.c20crv3` |

## Conventions (all datasets)

- **Domain** `bigeu`: 85°N–30°N, 30°W–65°E, see `docs/bigeu_domain.md` and
  `gradpop/domain.py`. Snapped to the source's own grid (points on or inside
  the edges), no interpolation at download time. Latitude north -> south,
  longitude -30 … 65.
- **Time**: UTC. Accumulated / mean / max / min fields are labelled by the END of
  their interval, with `time_bnds` = (end − step, end] (as ERA5). How a source
  labels its intervals is set **per dataset in the code** (`write_box(...,
  label=...)`), never read from file attributes. Instantaneous fields keep
  their times.
- **Days** for MET Norway / seNorge: 06–06 UTC.
- Names and units follow ERA5 in the post-processed products; deviations go in
  the file metadata and here.
- **Never /tmp.** All output (archive, scratch, test runs, logs, pytest's
  temporary files) goes to Lustre. Scratch root: `<Lustre folder of the
  user>/tmp`, i.e. `/lustre/storeB/project/metkl/klinogrid/tmp` or
  `.../senorge2/tmp` (`gradpop/paths.py`; override with `GRADPOP_SCRATCH`). Scripts refuse an output folder under `/tmp`.
  Reason: on the PPI login nodes `/tmp` is part of a small root disk shared by
  all users; on 11 Dec 2026 it was full and a test run crashed writing there.

## Layout

```
gradpop/
  paths.py         Lustre scratch / archive roots, /tmp guard
  domain.py        box definition, lat/lon index selection, 0..360 handling
  timeaxis.py      time units, start -> end relabelling, month helpers
  ncio.py          read_box() from local/OPeNDAP files, write_box() archive format
  labelcheck.py    check time labelling of interval fields against ERA5
  era5/
    catalog.py     CDS datasets, variables, levels, times, SGE task -> kind/years
    archive.py     archive file names (unchanged from the original archive)
    cds.py         CDS request, GRIB -> NetCDF (one file per variable), checks
    download.py    monthly downloader: pipelined, resumable, done markers
    check.py       done / missing months, resubmit lines, leftover files
    products.py    ERA5 daily products: variables, units, rules, reader of the 6-hourly files
    daily.py       ERA5 daily files for one month (CLI)
    zarr.py        ERA5 Zarr stores: configuration and CLI
  post/            post-processing shared by all datasets (NORA3 conventions)
    rules.py       day definitions 0606/1818/0000, daily rules, BitRound
    derive.py      specific / relative humidity, wind speed and direction
    daily.py       generic engine: 6-hourly values -> monthly daily files
    zarr.py        anemoi Zarr stores of the daily files (port of NORA3 make_zarr.py)
    anemoi_cli.py  anemoi-datasets with small NetCDF caches (Zarr job steps)
  c20crv3/
    psl.py         PSL paths/URLs (OPeNDAP, NCSS, HTTPS), SI/MO stream, labels, fetch()
    catalog.py     production variable list, task -> year order, stream blocks
    download.py    production downloader: one year, whole files over HTTPS, box cut
    check.py       done / missing variable-years, resubmit lines
    qc.py          archive quality check: done markers, monthly statistics, New-Year steps
    sixh.py        3-hourly archive -> 6-hourly files with NORA3 names and units
    daily.py       daily files 0606/1818/0000 from the 6-hourly files (gradpop.post engine)
    zarr.py        daily Zarr (anemoi) stores: config for gradpop.post.zarr
    test_access.py step-0 access test (see below)
sge/run_20crv3.sh  SGE array job: one task per year, -tc 3
sge/run_20crv3_qc.sh  SGE array job: archive QC, one task per decade, -tc 10
sge/run_20crv3_6h.sh  SGE array job: 20CRv3 6-hourly files, one task per year, -tc 10
sge/run_20crv3_daily.sh  SGE array job: 20CRv3 daily files, one task per year, -tc 10
sge/run_20crv3_zarr.sh, sge/submit_20crv3_zarr.sh  20CRv3 Zarr stores (init -> load -> final)
sge/run_era5.sh    SGE array job (user senorge2): one task per kind x 3 years, -tc 3
sge/run_era5_daily.sh  SGE array job (user senorge2): ERA5 daily files, one task per month
sge/run_era5_zarr.sh, sge/submit_era5_zarr.sh  ERA5 Zarr stores (init -> load -> final)
env/               anemoi environment (Python 3.13, pinned as NORA3_postproc): setup + profile
requirements-era5.txt  extra packages for ERA5 (cdsapi, cfgrib, eccodes, xarray)
conftest.py        pytest: import path; base temp folder on Lustre when available
tests/             pytest, synthetic data only (no network)
docs/              domain note
```

## Setup on PPI

```bash
source ~/etc/profile_rhel8_python.sh      # python 3.10, numpy, netCDF4 (use python3)
cd ~/projects/gradpop
python3 -m pytest -q                      # synthetic data only, about 1-2 minutes
```

No installation is needed; run scripts with `python3 -m ...` from the repo folder.
If pytest is missing: `python3 -m pip install --user pytest`.
On PPI, pytest's temporary files go to
`/lustre/storeB/project/metkl/klinogrid/tmp/pytest_gradpop` (set in
`conftest.py`; pytest empties that folder at the start of each run).

## ERA5 (Copernicus CDS)

Owner on PPI: **senorge2** (archive, CDS API key `~/.cdsapirc`, SGE project
`Datakvalitet_og_romlig_analyse`). The archive was built in Nov–Dec 2026 with
the scripts in `~senorge2/scripts/cds_era5/`; `gradpop.era5` is the same code
as a package and keeps the archive **exactly** as it is (folders, file names,
done markers, tasks). It never deletes or overwrites archive files: months with
a done marker are skipped, existing NetCDF files are kept; only the temporary
GRIB of a month is removed after its conversion.

Archive: `/lustre/storeB/project/metkl/senorge2/archive/era5/original_bigeu`
(`paths.era5_archive()`, override with `GRADPOP_ERA5_ARCHIVE`).

```
nc/sfc/<var>/<YYYY>/era5_sfc_<var>_<YYYYMM>.nc     hourly, 21 variables
nc/plev/<var>/<YYYY>/era5_plev_<var>_<YYYYMM>.nc   00/06/12/18 UTC, 7 variables x 8 levels
nc/const/era5_const_{z,lsm}.nc
done/<kind>/<YYYY>/era5_<kind>_<YYYYMM>.done       month finished and checked
grib/<kind>/                                       temporary GRIB (one per running task)
```

- Grid: 0.25°, the bigeu box from CDS (`area` = [85, −30, 30, 65]), 221 × 381.
- Single levels (`sfc`, all 24 hours): t2m, mx2t, mn2t, d2m, tp, sf, lsp, cp, sd,
  rsn, msl, sp, u10, v10, fg10, tcc, ssrd, strd, e, ro, tcwv. Accumulated and
  max/min values at hour *h* cover *h*−1 → *h*. 1940-01: these fields start at
  07 UTC (737 of 744 hours; accepted).
- Pressure levels (`plev`, 00/06/12/18 UTC, instantaneous): z, t, q, u, v, w, cc
  at 300, 500, 700, 850, 900, 925, 950, 1000 hPa.
- Constants: z (surface geopotential), lsm.
- CDS renamed `evaporation` → `total_evaporation` on 15 Dec 2026 (data
  unchanged; NetCDF short name still `e` — to be confirmed on the next download).
- One CDS request per month and kind (all variables together) as GRIB, converted
  to one NetCDF per variable: time `valid_time` (double, hours since 1900-01-01;
  hourly sfc files written before 18 Dec 2026 have int64 time, same values),
  data float32, zlib 4. A month gets its done marker only when every variable
  has all its time steps.
- Months that ended less than 6 days ago are not requested (ERA5T lag). The
  latest ~3 months are preliminary ERA5T; they are replaced by final ERA5 about
  3 months later (2026-09 … 11: mid-March 2027).

Setup (once, as senorge2): the venv `era5` on the module Python,

```bash
source ~/etc/profile_rhel8_python.sh
python3 -m venv --system-site-packages ~/venvs/era5
~/venvs/era5/bin/pip install -r ~/projects/gradpop/requirements-era5.txt
```

then always `source ~/etc/profile_rhel8_python.sh era5`. The ERA5 tests need
cfgrib/eccodes and are skipped without them.

Use (from `~/projects/gradpop`):

```bash
python3 -m gradpop.era5.check                              # done / missing, resubmit lines
python3 -m gradpop.era5.download --task 58 --print-task    # task 58 = plev 2024-2026
qsub -t 58 sge/run_era5.sh                                 # one task (done months skipped)
qsub -t 16-18 sge/run_era5.sh                              # one range per qsub
python3 -m gradpop.era5.download --kind sfc --years 2020 2020 --months 1 \
    --outdir /lustre/storeB/project/metkl/senorge2/tmp/era5_test --area 61 10 59 12
python3 -m gradpop.era5.download --kind const              # z, lsm (done once)
```

Logs: `/lustre/storeB/project/metkl/senorge2/log/cds_era5/era5_bigeu.o<job>.<task>`
(`grep FAILED`; each task ends with `finished: N ok, M failed` and
`exit code N`). Each task needs < 1 GB; most of the time is the CDS queue
(about 45–120 min per sfc month, 20–35 min per plev month).

Notes from the archive run: jobs were killed from outside twice (9 and 13 Dec
2026, cluster events); resubmitting the same tasks resumed cleanly (a leftover
GRIB is converted without a new download; leftover `*.part` files are
incomplete and can be deleted when no task is running).

### ERA5 daily products (0606, 1818, 0000)

Daily files made **from the existing 6-hourly files** (`6h/sfc/`, `nc/plev/`; read
only) with the day definitions, rules and file conventions of the NORA3 daily
datasets (NORA3_postproc, `nora3_6h/daily.py`; project note
`nora3_daily_aggregation.md`). The engine is shared (`gradpop/post/`); the ERA5
choices are in `gradpop/era5/products.py`.

```
daily/<def>/<sfc|pl>/YYYY/era5_daily_<def>_<kind>_YYYYMM.nc     def = 0606, 1818, 0000
daily/logs/YYYY/daily_missing_YYYYMM.txt                         incomplete days (if any)
```

| definition | window for day D | label |
|---|---|---|
| 0606 | (D−1 06 UTC, D 06 UTC] | end date D (MET Norway / Frost / seNorge) |
| 1818 | (D−1 18 UTC, D 18 UTC] | end date D |
| 0000 | (D 00 UTC, D+1 00 UTC] | calendar day D |

Five 6-hourly stamps s0 … s4 per window. `sum` = s1+…+s4; `mean4` = (s1+…+s4)/4;
`max4` / `min4` over s1…s4; `trap` = (s0/2 + s1 + s2 + s3 + s4/2)/4; `uvdir` =
direction of the trapezoidal mean u10, v10. A day is written only if all five
stamps are present (reference t2m / t finite there); `time` = D 00 UTC,
`time_bnds` = the window (hours since 1900-01-01, as the rest of the ERA5 archive).

Surface (`sfc`), names and units as NORA3 for the same variables:

| rule | variables | units |
|---|---|---|
| mean4 | t2m | K |
| max4 / min4 | mx2t, fg10 / mn2t | K, m s-1 |
| sum | tp, sf, cp, e, ro (ERA5 m × 1000) | kg m-2 |
| sum | ssrd, strd | J m-2 |
| trap | msl, sp (Pa), tcc (1), tcwv (kg m-2), sd (m × 1000 → kg m-2), rsn (kg m-3), u10, v10 (m s-1) | |
| trap | q2m (from d2m, sp at each stamp; IFS Tetens over water) | kg kg-1 |
| trap | si10 (from u10, v10 at each stamp) | m s-1 |
| uvdir | wdir10 (blowing FROM, clockwise from north; circular, not an ML channel) | degree |

Pressure levels (`pl`, 300, 500, 700, 850, 900, 925, 950, 1000 hPa), all `trap`:
z, t, q, r (fraction, from q, t, p; over water, not clipped), u, v, cc.

Not produced: `es` (not downloaded), `w` (not wanted), `lsp` (= tp − cp), `d2m`
(carried by q2m and sp). `e` keeps the ERA5 sign (negative = evaporation, as NORA3).
Float32, zlib 4 + shuffle, one chunk per day (and level), BitRound with NORA3's
mantissa bits (14 temperatures and z, 16 pressures, 12 otherwise),
`_FillValue` 9.96921e36, attributes `cell_methods`, `aggregation_rule`,
`precision_kept_mantissa_bits`, `day_definition`, `time_label`. Files are written
as `.part` and renamed; existing files are skipped unless `--overwrite`.

Ends of the record: sfc 0000 and all 0606/1818 start on 1940-01-02 (ERA5 starts
1940-01-01 00 UTC; the 6-hourly surface stamp 1940-01-01 00 does not exist); pl
0000 starts on 1940-01-01. The last complete days need the stamp after the end of
the archive: they are added when the next month is downloaded (rerun that month
with `--overwrite`).

```bash
python3 -m gradpop.era5.daily --task 961 --print-task      # task 1 = 1940-01, 961 = 2020-01
python3 -m gradpop.era5.daily --month 2020-01              # one month, interactively
qsub -t 961 sge/run_era5_daily.sh                          # test month in the queue
qsub sge/run_era5_daily.sh                                 # 1940-01 .. 2026-11 (1043 tasks, -tc 20)
```

### ERA5 Zarr stores for anemoi / the WeatherGenerator

Built from the daily files exactly as the NORA3 stores (NORA3_postproc
`scripts/make_zarr.py`, commit 400b92a; project note `nora3_zarr_handoff.md`):
one store per day definition and decade, Zarr v3 with 10 dates per shard,
chunk = one date x all variables x all points, Blosc zstd 3 + bitshuffle.

```
zarr/daily/<def>/era5-0p25-bigeu-daily-<def>-<Y0>-<Y1>-v1.zarr   final stores
zarr/build/<def>/...       temporary Zarr v2 store (anemoi-datasets init/load)
zarr/recipes/<name>.yaml   recipes        zarr/logs/<def>/   step logs
zarr/aux/era5_invariant_for_anemoi.nc     z, lsm with a time axis (1940-01-01)
```

- Decades as NORA3 (1941-1950, ..., 2021-2030); the first store starts on the first
  complete day 1940-01-02 (label 1940-1950); the last ends on the last complete day
  (2026-11-30; 0000: 2026-11-29). 9 stores x 3 definitions.
- Variables: the 22 surface fields, the 7 pressure-level fields on 8 levels
  (`<var>_<hPa>`: `t_850`, `r_300`, ...), `z` and `lsm` (constant), and 6 forcings
  (cos/sin of julian_day, latitude, longitude): 86. Grid: 221 x 381 = 84 201 points.
- Statistics: all ERA5 days 1940-01-02 .. 2025-12-31, written into every store by
  `stats` (exact combination); each store keeps its own as `decade_*`.

Environment (once, as senorge2): `env/setup_anemoi_venv.sh` (uv, Python 3.13,
`env/requirements-anemoi.txt`) and `cp env/profile_anemoi.sh ~/etc/`.

```bash
source ~/etc/profile_anemoi.sh && cd ~/projects/gradpop
python3 -m gradpop.era5.zarr list                     # stores and their state
sge/submit_era5_zarr.sh 0606 2021                     # one store: init -> 10 load tasks -> final
python3 -m gradpop.era5.zarr check 0606 2021          # (also done by the final step)
python3 -m gradpop.era5.zarr stats --dry-run          # after all stores of a definition
python3 -m gradpop.era5.zarr stats
python3 -m gradpop.era5.zarr wg 0606                  # WeatherGenerator stream (anemoi concat)
```

## 20CRv3 at NOAA PSL

- Ensemble mean (and spreads) on a regular 1° grid (interpolated from the
  native T254 Gaussian grid), 3-hourly, one file per variable and year,
  `SI` stream for ≤ 1980, `MO` for ≥ 1981.
- **Access method for production: whole yearly files over HTTPS**, box cut
  locally. Step 0 (11 Dec 2026) showed that subsetting (OPeNDAP or NCSS) pays
  about 160 s for the first access to every month, because PSL reads its
  4–10 GB yearly files (~2–3 MB/s), while a whole year of `air` on pressure
  levels (4.5 GB) downloaded in 205 s (~22 MB/s). All methods give identical
  values. OPeNDAP and NCSS (two boxes) remain in `test_access`.
- **Time labels**: interval fields (accumulations, means, max/min) are labelled
  by the END of the 3-h interval: the value at T covers (T−3h, T], as ERA5. The
  files' `coordinate_defines = "start"` attribute is wrong for this purpose
  (instantaneous `air.2m` carries it too) and is ignored. Measured against ERA5,
  July 1950: `dswrf` vs `ssrd` r = 0.97 at lag −3 h vs 0.64 at lag 0; the Norway
  daily cycle peaks at label 12 (09–12 UTC). So 20CRv3 values are **not**
  shifted; only `time_bnds` are added.

## 20CRv3 production download (ensemble mean)

Variables (`gradpop/c20crv3/catalog.py`, decided 12 Dec 2026), archive keys
with the PSL file in brackets:

- surface (21): `air2m` (air.2m), `tmax2m`, `tmin2m`, `shum2m` (specific
  humidity), `uwnd10m`, `vwnd10m`, `apcp` (total precipitation, 3-h
  accumulation), `weasd` (snow water equivalent, = ERA5 `sd` × 1000),
  `snod` (snow depth in m; snow density = weasd/snod, ERA5 `rsn`),
  `dswrf`, `dlwrf` (dswrf.sfc, dlwrf.sfc), `lhtfl`, `shtfl` (lhtfl, shtfl; 3-h means), `prmsl`, `pres` (pres.sfc),
  `tcdc` (tcdc.eatm), `pr_wtr` (pr_wtr.eatm), `skt`, `snowc`, `hpbl`, `icec`
- pressure levels (6) on 1000, 975, 950, 925, 900, 850, 700, 500, 300 hPa:
  `air`, `hgt`, `shum`, `uwnd`, `vwnd`, `omega`
- constants: `hgt_sfc` (surface height), `land` (land-sea mask)

Not downloaded on purpose: convective precipitation and precipitation rates
(`acpcp`, `prate`, `cprat`), `cpofp`, the categorical precipitation types,
`runoff`, `ssrunoff`, `rhum` (derivable from `shum`, temperature,
pressure). The spread is a separate, later run.

Archive (`/lustre/storeB/project/metkl/klinogrid/archive/20crv3/original_bigeu`):

```
nc/sfc/<key>/<YYYY>/20crv3_sfc_<key>_<YYYYMM>.nc     3-hourly, 56 x 96, native names/units
nc/plev/<key>/<YYYY>/20crv3_plev_<key>_<YYYYMM>.nc   3-hourly, 9 levels
nc/const/20crv3_const_<key>.nc
done/<sfc|plev>/<YYYY>/<key>.done                     JSON: PSL file, bytes, timings, per-month checks
done/const/<key>.done
log/<YYYY>/run_20crv3_<YYYY>_<job>.<task>.log          ends with "exit code N"
```

Missing values: `snod` and `snowc` have no value over open sea (land / sea-ice
only fields, as PSL delivers them; `land_only` in `catalog.py`). Their NaNs are
expected: they are logged as one information line per variable and noted in
the file attribute `missing_values`; they are filled only in later products
(e.g. 0 over open water). Missing values in any other field give a WARNING.

Every monthly file has the attributes `source`, `psl_file`, `stream` (SI/MO),
`production_stream` (e.g. `1951-1955`; joins between streams on 1 January of
years ending in 1 and 6) and `citation`. Interval fields have `time_bnds`.

Steps on PPI:

```bash
source ~/etc/profile_rhel8_python.sh
cd ~/projects/gradpop
# 1. dry run: file names, sizes, variable names, kinds, levels (no download)
python3 -m gradpop.c20crv3.download --year 1950 --kinds const sfc plev --dry-run
python3 -m gradpop.c20crv3.download --year 1990 --kinds sfc plev --dry-run
# 2. one task (1940 + constants), check its log
qsub -t 1 sge/run_20crv3.sh
# 3. all tasks (done variable-years are skipped), at most 3 at a time
qsub sge/run_20crv3.sh
# 4. progress and resubmit lines
python3 -m gradpop.c20crv3.check
```

Task order: 1 = 1940 … 76 = 2015 (ERA5 overlap first), 77 = 1939 … 180 = 1836
(`python3 -m gradpop.c20crv3.download --print-year --task N`). Each task
downloads one yearly file at a time to
`/lustre/storeB/project/metkl/klinogrid/tmp/20crv3_dl/<job>.<task>/` (up to
~10 GB), cuts the box month by month, and deletes it. A failing variable is
reported and the task goes on; rerunning only redoes what has no done marker.
Measured on PPI (task 1 = 1940, 12 Dec 2026): 52 GB of PSL files, 1 h 50 min
(surface files ~3 MB/s, pressure-level files 8.5-12 MB/s). So ~2 h per year
and ~4-5 days for 1836-2015 with 3 tasks; `h_rt=12:00:00` leaves margin.

## 20CRv3 archive quality check

`gradpop.c20crv3.qc` checks the downloaded archive (Lustre only, no PSL).

Part A, `markers`: reads only the done markers (seconds). Per variable-year:
missing values (the expected ones of the land-only `snod`/`snowc` kept apart;
any other missing value is listed), land-only missing values per time step
(per decade, and years far from their ±5 neighbouring years), file sizes far
from the neighbouring years of the same variable, download speeds, total
volume. "Far from the neighbours" = robust z > 4 of the residual from a robust
straight line (Theil–Sen) through the ±5 neighbouring years, so slow trends
(e.g. fewer `snod` values as Arctic sea ice shrinks) are not flagged.

Part B, `part` + `merge`: reads the monthly files. Series: the 21 surface
fields and the 6 pressure-level fields at 850 and 500 hPa (33). Regions: the
whole box, Norway (58–71N, 5–31E), Norway land (land fraction ≥ 0.5 from the
constant `land`). Per series, region and month: mean, minimum, maximum,
missing count, number of values outside generous physical limits (`LIMITS` in
`qc.py`; `tcdc` up to 100.5 %, PSL's packing rounding). Per year: the mean of all stamps on 1 January and on 31 December.
`merge` computes the New-Year steps (1 Jan Y − 31 Dec Y−1) and flags a step at
a production-stream join (1 Jan of 1841, 1846, …, 2011; 1981 is also the SI →
MO switch) when its robust z-score against the ordinary New Years of the same
series and region is above 4 (z = (x − median) / (1.4826 · MAD)). This is
meant for the slow fields (`weasd`, `snod`, `snowc`, `icec`, also `skt`);
for fast fields the day-to-day weather hides most jumps.

```bash
source ~/etc/profile_rhel8_python.sh
cd ~/projects/gradpop
python3 -m gradpop.c20crv3.qc markers     # part A: qc/markers.csv, qc/markers_report.txt
qsub -t 18 sge/run_20crv3_qc.sh           # part B, one decade first (2006-2015)
qsub sge/run_20crv3_qc.sh                 # all 18 decades (done decades are simply redone)
python3 -m gradpop.c20crv3.qc merge       # qc/qc_20crv3_summary.nc, qc/qc_report.txt
python3 -m gradpop.c20crv3.qc jumps --series weasd   # where the join jumps sit (a few minutes)
```

`jumps` reads 31 December and 1 January of every New Year of one series
(`--series weasd`, `snod`, `icec`, `air_850`, …) and writes
`qc/jumps_<series>.nc`: the step map per year (year × latitude × longitude),
a robust z-score per grid point against the ordinary New Years, and the median
and robust SD of the ordinary steps. It prints, for each join, the share of
grid points with |z| > 4 and the strongest point.

Output in `<archive>/qc/`: `part/qc_part_<Y0>_<Y1>.nc` per decade,
`qc_20crv3_summary.nc` (a few MB; dimensions series × region × year × month)
and the text reports. Logs: `<archive>/log/qc/run_20crv3_qc_<Y0>_<job>.<task>.log`,
ending with `exit code N` (1 if a monthly file is missing). Expected time:
some minutes to half an hour per decade.

## 20CRv3 6-hourly files (NORA3 names and units)

`gradpop.c20crv3.sixh` turns the 3-hourly archive into 6-hourly files, the
first product step (daily files and Zarr follow, through `gradpop.post`):

```
<archive>/6h/sfc/<name>/<YYYY>/20crv3_6h_sfc_<name>_<YYYYMM>.nc   23 variables
<archive>/6h/pl/<name>/<YYYY>/20crv3_6h_pl_<name>_<YYYYMM>.nc     z t q u v w, 9 levels
```

Stamps 00/06/12/18 UTC of the days of the month, for every variable. Period
fields cover (T-6h, T] and have `time_bnds`; instantaneous fields are the value
at T. From the two 3-hourly values at T-3h and T (end-labelled at PSL):

| 6-hourly | from | rule | units |
|---|---|---|---|
| t2m | air2m | mean of T-3h and T | K |
| mx2t, mn2t | tmax2m, tmin2m | max / min | K |
| tp | apcp | sum | kg m-2 |
| ssrd, strd | dswrf, dlwrf | mean x 21600 s | J m-2 |
| e | lhtfl | −mean x 21600 / 2.501e6 (negative = evaporation) | kg m-2 |
| slhf, sshf | lhtfl, shtfl | −mean x 21600 (ERA5 sign: downward positive) | J m-2 |
| msl, sp, q2m, tcwv, sd | prmsl, pres, shum2m, pr_wtr, weasd | value at T | Pa, Pa, kg kg-1, kg m-2, kg m-2 |
| tcc | tcdc | /100, clipped to 0..1 | 1 |
| sde, snowc | snod, snowc | value at T, 0 over open water | m, % |
| rsn | weasd / snod | where snow depth ≥ 1 cm, else 100 | kg m-3 |
| skt, blh, siconc | skt, hpbl, icec | value at T | K, m, 1 |
| u10, v10 | uwnd10m, vwnd10m | value at T | m s-1 |
| z, t, q, u, v, w (pl) | hgt x 9.80665, air, shum, uwnd, vwnd, omega | value at T | m2 s-2, K, kg kg-1, m s-1, m s-1, Pa s-1 |

At 00 UTC on the 1st the value at T-3h comes from the previous month's file; at
1836-01-01 00 UTC there is none, so the period fields are missing at that one
stamp. Not available in 20CRv3: fg10, sf, cp, ro. Wind speed and direction
(si10, wdir10) and relative humidity (r) are derived in the daily step, as for
ERA5. Every file notes the production stream and the stream joins (snow can
jump on 1 January of years ending in 1 and 6; see the QC).

```bash
source ~/etc/profile_rhel8_python.sh
cd ~/projects/gradpop
python3 -m gradpop.c20crv3.sixh --year 1950 --months 1      # quick look, one month
qsub -t 115 sge/run_20crv3_6h.sh                            # one year (1950)
qsub sge/run_20crv3_6h.sh                                   # all years (existing files are skipped)
```

Logs: `<archive>/log/6h/run_20crv3_6h_<YYYY>_<job>.<task>.log`, ending with
`exit code N`. A failing variable-month is reported and the year goes on.

## 20CRv3 daily files (0606, 1818, 0000)

`gradpop.c20crv3.daily` describes 20CRv3 to the shared daily engine
(`gradpop.post.daily`, as ERA5) and reads the 6-hourly files:

```
<archive>/daily/<0606|1818|0000>/<sfc|pl>/YYYY/20crv3_daily_<def>_<kind>_YYYYMM.nc
```

NORA3 day definitions, rules, BitRound and file conventions (see the ERA5
daily section). Surface (25): `t2m` mean4 (= mean of the 8 three-hourly values
ending in the day); `mx2t` max4; `mn2t` min4; `tp`, `ssrd`, `strd`, `e`,
`slhf`, `sshf` sum; trapezoidal `msl`, `sp`, `q2m`, `tcc`, `tcwv`, `sd`,
`sde`, `rsn`, `snowc`, `skt`, `blh`, `siconc`, `u10`, `v10`, `si10`;
`wdir10` from the daily mean wind. Pressure levels (7 on 300 … 1000 hPa, 9
levels incl. 975): `z`, `t`, `q`, `r` (derived as ERA5), `u`, `v`, `w`.
Not in 20CRv3: `fg10`, `sf`, `cp`, `ro`. The snow fields carry a note on the
stream joins.

The first day (1 January 1836) is incomplete for every definition (no 1835
data); for 0000 the last day, 31 December 2015, needs 2016-01-01 00 UTC and is
missing too. Incomplete days are listed in `daily/logs/YYYY/daily_missing_YYYYMM.txt`.

```bash
source ~/etc/profile_rhel8_python.sh
cd ~/projects/gradpop
python3 -m gradpop.c20crv3.daily --year 1950 --months 1    # one month, interactive
qsub -t 115 sge/run_20crv3_daily.sh                        # one year (1950)
qsub sge/run_20crv3_daily.sh                               # all years, after all 6-hourly files
```

A year needs the 6-hourly files of its neighbouring months too (31 Dec of the
year before, 1 Jan of the year after), so run it after the 6-hourly step is
complete. Logs: `<archive>/log/daily/run_20crv3_daily_<YYYY>_<job>.<task>.log`,
ending with `exit code N`.

## 20CRv3 Zarr stores for anemoi / the WeatherGenerator

`gradpop.c20crv3.zarr` gives the shared builder (`gradpop.post.zarr`, as ERA5
and NORA3) its configuration. Stores, one per day definition and period:

```
<archive>/zarr/daily/<def>/20crv3-1p0-bigeu-daily-<def>-<Y0>-<Y1>-v1.zarr
```

Periods: 1836-1850 (from the first complete day, 1836-01-02), then decades
as NORA3: 1851-1860, …, 2001-2010, 2011-2020 (ends 2015-12-31; 0000 ends
2015-12-30). 18 stores per definition, 54 in all. Variables: the daily fields
(pressure levels as `<var>_<hPa>`), constants `z` (hgt_sfc × 9.80665) and
`lsm` (land), and the 6 forcings. Statistics over all days 1836-01-02 …
2015-12-31, written into every store by `stats`.

Runs in the anemoi environment (`source ~/etc/profile_anemoi.sh`;
`~/venvs/anemoi`, env/). After all daily files exist:

```bash
cd ~/projects/gradpop
sge/submit_20crv3_zarr.sh 0606 1951        # one store first; check its logs
sge/submit_20crv3_zarr.sh all              # all 54: three chains (one per definition),
                                           # each store waiting for the previous one
source ~/etc/profile_anemoi.sh
python3 -m gradpop.c20crv3.zarr list       # state of every store
python3 -m gradpop.c20crv3.zarr stats      # when all are built: combined statistics
python3 -m gradpop.c20crv3.zarr wg 0606    # WeatherGenerator stream block
```

Logs: `<archive>/zarr/logs/<def>/<name>_<step>.log`, ending with `exit code N`.
A failed step exits with 100, so the waiting jobs stay on hold (Eqw).

## 20CRv3 step 0: access test

Tries the access methods for a few files and months; checks grid (56 x 96,
lat 85 -> 30, lon -30 … 65), time axis (3-hourly), levels and missing values;
compares the methods; writes one archive-format file per variable; tests the
routes for one spread file; and checks the time labelling of `apcp` and
`dswrf` against ERA5 `tp` and `ssrd` (expected: end-labelled).

```bash
source ~/etc/profile_rhel8_python.sh
cd ~/projects/gradpop
python3 -m gradpop.c20crv3.test_access
```

Defaults: months `1950-01 1990-07`, files `apcp dswrf t2m air_prs`, methods
`opendap ncss2` (also available: `ncss1`, `https`), spread file `apcp` with
methods `opendap ncss2 https`, ERA5 from
`/lustre/storeB/project/metkl/senorge2/archive/era5/original_bigeu/nc/sfc`,
output in `/lustre/storeB/project/metkl/klinogrid/tmp/gradpop_test`:
`nc/` (archive-format test files), `summary.json`, and the log
`test_access_<YYYYmmdd_HHMM>.log` (same text as on screen). Downloads in
`raw/` are deleted after reading unless `--keep-raw` is given.
The log ends with `exit code 0` if every check passed; otherwise the problems
are listed (a write error is reported and the run continues).

Reading the label check: the table gives correlations between 20CRv3 values
labelled s and ERA5 periods ending at s + 3 h + lag. Best at lag −3: the value
at s covers (s−3h, s] (end-labelled, expected); best at lag 0: it covers
[s, s+3h) (start-labelled).

## Workflow

Code changes come as `git format-patch` files (0001, 0002, …, author `klinogrid`),
applied on PPI with `git am 00NN-name.patch` (once) and pushed from there.
`*.patch` is in `.gitignore`.

## References

ERA5: Hersbach et al. (2020, QJRMS, doi:10.1002/qj.3803); Copernicus Climate
Change Service (C3S) Climate Data Store: ERA5 hourly data on single levels
(doi:10.24381/cds.adbb2d47) and on pressure levels from 1940 to present.

20CRv3: Slivinski et al. (2019, QJRMS, doi:10.1002/qj.3598); Slivinski et al.
(2021, J. Climate, doi:10.1175/JCLI-D-20-0505.1); dataset doi:10.5065/H93G-WS83.
Data from NOAA PSL, Boulder, Colorado, USA (https://psl.noaa.gov).
