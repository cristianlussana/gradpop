# "bigeu" domain (Europe / MEPS + buffer)

Used for the ERA5 download (archive/era5/original_bigeu) and planned for other
reanalyses (e.g. 20CRv3), so all datasets share the same box.
In code: `gradpop.domain.BIGEU`.

## Box
- North 85°N, South 30°N, West 30°W, East 65°E
- CDS "area" order N/W/S/E:  [85, -30, 30, 65]   (cds_era5_grib.py --area 85 -30 30 65)
- Grid points (edges included): 0.25° -> 221 lat x 381 lon; 0.5° -> 111 x 191;
  1° -> 56 x 96
- Latitude stored north -> south (85 ... 30), as in ERA5.
- Longitude stored -30 ... 65 (-180..180 convention). For sources on 0..360:
  take lon 330..359.x and 0..65, concatenate, and relabel 330.. as -30..

## Why this box
Covers the whole MEPS (MetCoOp) 2.5 km domain with >= 10° buffer on every side,
more to the west/south (upstream). Includes Svalbard, Iceland, the Barents Sea,
the Mediterranean and western Russia.

MEPS domain (checked 20 Nov 2026 on a MEPS file from thredds.met.no):
- lat 49.77 .. 75.23 N, lon 18.12 W .. 54.24 E
- corners: SW 0.28E 50.32N, SE 33.03E 49.77N, NE 54.24E 71.58N, NW 18.12W 72.76N
- projection: Lambert, centre 63.3N 15E, 2.5 km, 949 x 1069 points

Buffer around MEPS: N ~10° (75.2 -> 85), S ~20° (49.8 -> 30), W ~12° (18.1 -> 30),
E ~11° (54.2 -> 65). Mainland Norway (58-71.2N, 4.5-31E) has >= 13° on all sides.

## Rule for other datasets
Same box at any resolution, snapped to the source's own grid (points on or
inside the edges); never interpolate just to match ERA5 at download time.

## Notes
- The first choice (85, -30, 30, 50) missed MEPS' NE corner (54.2E); widened to 65E.
