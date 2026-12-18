#!/bin/bash
#$ -P Datakvalitet_og_romlig_analyse
#$ -q research-r8.q
#$ -pe shmem-1 1
#$ -S /bin/bash
#$ -l h_rss=4G,mem_free=4G,h_data=4G,h_rt=12:00:00
#$ -j y
#$ -o /dev/null
#
# One step of building an ERA5 daily Zarr store, as senorge2 (submitted by
# sge/submit_era5_zarr.sh). Same steps as NORA3_postproc scripts/zarr_job.sh:
#   run_era5_zarr.sh init  <def> <period>           recipe + anemoi-datasets init (Zarr v2 build store)
#   run_era5_zarr.sh load  <def> <period> <nparts>  anemoi-datasets load, part SGE_TASK_ID of nparts
#   run_era5_zarr.sh final <def> <period>           finalise, copy to Zarr v3 with shards, check
#                                                   against the daily files, move into place,
#                                                   remove the build store
# Log: <archive>/zarr/logs/<def>/<name>_<step>[_<part>].log (ends with "exit code N").
# A failed step exits with 100: SGE puts it in error state (Eqw) and the jobs waiting
# for it stay on hold instead of running on an incomplete store.

STEP=$1; DEF=$2; PERIOD=$3; NPARTS=${4:-1}
REPO=${GRADPOP_REPO:-$HOME/projects/gradpop}
PROFILE=${GRADPOP_ANEMOI_PROFILE:-$HOME/etc/profile_anemoi.sh}
TRANSFERS=${GRADPOP_ZARR_TRANSFERS:-1}   # parallel blocks in copy (each holds 10 dates in memory)
EXTRA=${GRADPOP_ZARR_ARGS:-}             # extra options before the subcommand (tests: --periods ...)

# shellcheck disable=SC1090
source "$PROFILE" || { echo "ERROR: could not source $PROFILE"; exit 100; }
cd "$REPO" || exit 100

# One slot per job on 64-core nodes: limit thread pools and malloc arenas, or the
# virtual memory (h_data) is exhausted (as for NORA3).
export MALLOC_ARENA_MAX=2
export ZARR_THREADING__MAX_WORKERS=2
export ZARR_ASYNC__CONCURRENCY=4
export ANEMOI_CONFIG_DATASETS_STATISTICS_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
MZ="python3 -m gradpop.era5.zarr $EXTRA"
AD="python3 -m gradpop.post.anemoi_cli"      # anemoi-datasets with small NetCDF caches
eval "$($MZ paths "$DEF" "$PERIOD")" || exit 100

LOG=$ROOT/logs/$DEF/${NAME}_${STEP}.log
[ "$STEP" = load ] && LOG=$ROOT/logs/$DEF/${NAME}_load_${SGE_TASK_ID}.log
mkdir -p "$(dirname "$LOG")" && exec >"$LOG" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  $STEP $DEF $PERIOD"
echo "store $NAME ($NDAYS days)"
set -x

case $STEP in
init)
    $MZ recipe "$DEF" "$PERIOD" || exit 100
    mkdir -p "$(dirname "$BUILD")"
    $AD init "$RECIPE" "$BUILD" --overwrite || exit 100
    ;;
load)
    $AD load "$BUILD" --parts "$SGE_TASK_ID/$NPARTS" || exit 100
    ;;
final)
    if ! $MZ loaded "$DEF" "$PERIOD"; then
        # parallel load tasks can overwrite each other's "group done" flags: load what is missing
        echo "repair: anemoi-datasets load --parts 1/1"
        $AD load "$BUILD" --parts 1/1 || exit 100
        $MZ loaded "$DEF" "$PERIOD" || exit 100
    fi
    $AD finalise "$BUILD" || exit 100
    rm -rf "$TMPFINAL"; mkdir -p "$(dirname "$TMPFINAL")"
    $AD copy "$BUILD" "$TMPFINAL" --format zarr3 --reshard "$SHARD" --block-size "$SHARD" \
        --transfers "$TRANSFERS" || exit 100
    $MZ check "$DEF" "$PERIOD" --path "$TMPFINAL" || exit 100
    if [ -e "$FINAL" ]; then mv "$FINAL" "$FINAL.old" && rm -rf "$FINAL.old"; fi
    mv "$TMPFINAL" "$FINAL" || exit 100
    rm -rf "$BUILD" "$BUILD.work_dir"
    echo "files in $FINAL: $(find "$FINAL" | wc -l)   size: $(du -sh "$FINAL" | cut -f1)"
    true
    ;;
*)
    echo "unknown step $STEP"; exit 2 ;;
esac
rc=$?
set +x
echo "===== exit code $rc"
exit $rc
