# gradpop — Global ReAnalyses Download and POst-Process

Download global reanalyses for a fixed regional box and post-process them to a
common archive format (ERA5 conventions), as driver data for a foundation model
that retrieves very local information over Norway / the MEPS domain.

Datasets:

| dataset | status | sub-package |
|---|---|---|
| ERA5 (CDS) | downloaded with `~/scripts/cds_era5/` (to be moved in later) | – |
| NOAA-CIRES-DOE 20CRv3 (NOAA PSL) | step 0: access test | `gradpop.c20crv3` |

## Conventions (all datasets)

- **Domain** `bigeu`: 85°N–30°N, 30°W–65°E, see `docs/bigeu_domain.md` and
  `gradpop/domain.py`. Snapped to the source's own grid (points on or inside
  the edges), no interpolation at download time. Latitude north -> south,
  longitude -30 … 65.
- **Time**: UTC. Accumulated / mean / max / min fields are labelled by the END of
  their interval, with `time_bnds` = (end − step, end] (as ERA5). Sources that
  label by the start (20CRv3 at PSL: `coordinate_defines = "start"`) are
  relabelled (`gradpop/timeaxis.py`). Instantaneous fields keep their times.
- **Days** for MET Norway / seNorge: 06–06 UTC.
- Names and units follow ERA5 in the post-processed products; deviations go in
  the file metadata and here.

## Layout

```
gradpop/
  domain.py        box definition, lat/lon index selection, 0..360 handling
  timeaxis.py      time units, start -> end relabelling, month helpers
  ncio.py          read_box() from local/OPeNDAP files, write_box() archive format
  labelcheck.py    check time labelling of interval fields against ERA5
  c20crv3/
    psl.py         PSL paths/URLs (NCSS, OPeNDAP, HTTPS), SI/MO stream, fetch()
    test_access.py step-0 access test (see below)
tests/             pytest, synthetic data only (no network)
docs/              domain note
```

## Setup on PPI

```bash
source ~/etc/profile_rhel8_python.sh      # python 3.10, numpy, netCDF4
cd ~/projects/gradpop
python -m pytest -q                       # all tests use synthetic data
```

No installation is needed; run scripts with `python -m ...` from the repo folder.
If pytest is missing: `pip install --user pytest`.

## 20CRv3 step 0: access test

Tries NetCDF Subset Service (one box and two boxes), OPeNDAP and a whole-file
HTTPS download for a few files and months; checks grid (56 x 96, lat 85 -> 30,
lon -30 … 65), time axis (3-hourly, 248 steps in July), levels and missing
values; compares the methods; reads one spread file; and checks the time
labelling of `apcp` and `dswrf` against ERA5 `tp` and `ssrd` from our archive.

```bash
source ~/etc/profile_rhel8_python.sh
cd ~/projects/gradpop
python -m gradpop.c20crv3.test_access --months 1950-07 1990-07 \
    --outdir /tmp/gradpop_test 2>&1 | tee /tmp/gradpop_test.log
```

Defaults: files `apcp dswrf t2m air_prs`, methods `ncss1 ncss2 opendap https`
(HTTPS only once: first file of the first month), spread file `apcp`, ERA5 from
`/lustre/storeB/project/metkl/senorge2/archive/era5/original_bigeu/nc/sfc`.
Output in `--outdir`: `raw/` (NCSS downloads), `nc/` (archive-format test files),
`summary.json`. The log ends with `exit code 0` if every check passed; otherwise
the problems are listed. Run it from a login node, outside PSL maintenance windows.

Reading the label check: the table gives correlations between 20CRv3 values
labelled s and ERA5 periods ending at s + 3 h + lag. Best at lag 0: the value at
s covers [s, s+3h) (start-labelled); best at lag −3: it covers (s−3h, s].

## Workflow

Code changes come as `git format-patch` files (0001, 0002, …, author `klinogrid`),
applied on PPI with `git am 00NN-name.patch` (once) and pushed from there.
`*.patch` is in `.gitignore`.

## References

20CRv3: Slivinski et al. (2019, QJRMS, doi:10.1002/qj.3598); Slivinski et al.
(2021, J. Climate, doi:10.1175/JCLI-D-20-0505.1); dataset doi:10.5065/H93G-WS83.
Data from NOAA PSL, Boulder, Colorado, USA (https://psl.noaa.gov).
