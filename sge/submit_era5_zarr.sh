#!/bin/bash
# Build one ERA5 daily Zarr store (definition x decade) with three chained SGE jobs,
# as senorge2: init -> load (array, NPARTS tasks) -> final (finalise, Zarr v3, check).
# Run on the login node from ~/projects/gradpop:
#
#   sge/submit_era5_zarr.sh 0606 2021            # store 2021-2030 (ends 2026-11), 10 load tasks
#   sge/submit_era5_zarr.sh 0606 1940            # first store 1940-1950
#   for d in 0606 1818 0000; do sge/submit_era5_zarr.sh $d 2011; done
#   sge/submit_era5_zarr.sh 0606 2021 10 final   # only the final step (FROM: init, load, final)
#
# Keep the running tasks within the queue limit (20-30): at most two stores at a time.
# Logs: <archive>/zarr/logs/<def>/. Same chain as NORA3_postproc scripts/submit_zarr.sh.
set -euo pipefail
DEF=$1; PERIOD=$2; NPARTS=${3:-10}; FROM=${4:-init}
REPO=${GRADPOP_REPO:-$HOME/projects/gradpop}
JOB=$REPO/sge/run_era5_zarr.sh
N="e${DEF}_${PERIOD}"

case $FROM in init|load|final) ;; *) echo "FROM must be init, load or final"; exit 2 ;; esac
hold=()                                       # GRADPOP_ZARR_HOLD: job the first step waits for
[ -n "${GRADPOP_ZARR_HOLD:-}" ] && hold=(-hold_jid "$GRADPOP_ZARR_HOLD")
if [ "$FROM" = init ]; then
    j1=$(qsub -terse -N "${N}_init" "${hold[@]}" "$JOB" init "$DEF" "$PERIOD")
    hold=(-hold_jid "$j1"); echo "init  $j1"
fi
if [ "$FROM" != final ]; then
    j2=$(qsub -terse -N "${N}_load" "${hold[@]}" -t "1-$NPARTS" -tc "$NPARTS" "$JOB" load "$DEF" "$PERIOD" "$NPARTS")
    j2=${j2%%.*}; hold=(-hold_jid "$j2"); echo "load  $j2 (tasks 1-$NPARTS)"
fi
j3=$(qsub -terse -N "${N}_final" "${hold[@]}" -l h_rss=8G,mem_free=8G,h_data=8G -l h_rt=24:00:00 \
     "$JOB" final "$DEF" "$PERIOD")
echo "final $j3   ($DEF $PERIOD)"
