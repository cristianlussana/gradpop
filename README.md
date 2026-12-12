# gradpop — Global ReAnalyses Download and POst-Process

Download global reanalyses for a fixed regional box and post-process them to a
common archive format (ERA5 conventions), as driver data for a foundation model
that retrieves very local information over Norway / the MEPS domain.

Datasets:

| dataset | status | sub-package |
|---|---|---|
| ERA5 (CDS) | downloaded with `~/scripts/cds_era5/` (to be moved in later) | – |
| NOAA-CIRES-DOE 20CRv3 (NOAA PSL) | production downloader (ensemble mean) | `gradpop.c20crv3` |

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
  temporary files) goes to Lustre. Scratch root:
  `/lustre/storeB/project/metkl/klinogrid/tmp` (`gradpop/paths.py`; override
  with `GRADPOP_SCRATCH`). Scripts refuse an output folder under `/tmp`.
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
  c20crv3/
    psl.py         PSL paths/URLs (OPeNDAP, NCSS, HTTPS), SI/MO stream, labels, fetch()
    catalog.py     production variable list, task -> year order, stream blocks
    download.py    production downloader: one year, whole files over HTTPS, box cut
    check.py       done / missing variable-years, resubmit lines
    test_access.py step-0 access test (see below)
sge/run_20crv3.sh  SGE array job: one task per year, -tc 3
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

20CRv3: Slivinski et al. (2019, QJRMS, doi:10.1002/qj.3598); Slivinski et al.
(2021, J. Climate, doi:10.1175/JCLI-D-20-0505.1); dataset doi:10.5065/H93G-WS83.
Data from NOAA PSL, Boulder, Colorado, USA (https://psl.noaa.gov).
