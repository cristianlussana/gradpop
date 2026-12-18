"""anemoi-datasets command line with small NetCDF caches (used by the Zarr job scripts).

anemoi-datasets opens the monthly NetCDF files again for every group of dates and
keeps them open (xarray keeps up to 128 files), and netCDF-C gives each variable a
chunk cache of up to 64 MiB. Memory then grows with every new month until the job's
limit. Here xarray keeps at most GRADPOP_XR_FILE_CACHE files (default 4) and each
variable caches at most GRADPOP_NC_CHUNK_CACHE bytes (default 4 MiB).
Same as NORA3_postproc scripts/anemoi_cli.py.

  python3 -m gradpop.post.anemoi_cli load <store> --parts 1/10   (arguments of anemoi-datasets)
"""
import os
import sys

import netCDF4
import xarray

xarray.set_options(file_cache_maxsize=int(os.environ.get("GRADPOP_XR_FILE_CACHE", "4")))
netCDF4.set_chunk_cache(size=int(os.environ.get("GRADPOP_NC_CHUNK_CACHE", str(4 * 1024 * 1024))),
                        nelems=101, preemption=0.75)

from anemoi.datasets.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "anemoi-datasets"
    sys.exit(main())
