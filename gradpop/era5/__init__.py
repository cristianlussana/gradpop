"""ERA5 (Copernicus CDS) for the bigeu box.

The archive (user senorge2, paths.era5_archive()) was built Nov-Dec 2026 with
the scripts in ~/scripts/cds_era5; this package reproduces and updates it with
exactly the same layout, file names and conventions:

  nc/sfc/<var>/<YYYY>/era5_sfc_<var>_<YYYYMM>.nc     hourly single levels
  nc/plev/<var>/<YYYY>/era5_plev_<var>_<YYYYMM>.nc   00/06/12/18 UTC, 8 levels
  nc/const/era5_const_<var>.nc                       z, lsm
  done/<kind>/<YYYY>/era5_<kind>_<YYYYMM>.done       month finished and checked

Modules: catalog (variables, levels, times, tasks), cds (CDS request,
GRIB -> NetCDF, checks), download (month loop), check (done / missing).
"""
