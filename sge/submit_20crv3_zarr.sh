#!/bin/bash
# Build one 20CRv3 daily Zarr store (definition x decade) with three chained SGE jobs,
# as klinogrid: init -> load (array, NPARTS tasks) -> final (finalise, Zarr v3, check).
# Run on the login node from ~/projects/gradpop, after all daily files exist:
#
#   sge/submit_20crv3_zarr.sh 0606 1951            # store 1951-1960, 4 load tasks
#   sge/submit_20crv3_zarr.sh 0606 1836            # first store 1836-1850
#   sge/submit_20crv3_zarr.sh 0606 1951 4 final    # only the final step (FROM: init, load, final)
#   sge/submit_20crv3_zarr.sh all                  # all 54 stores (3 definitions x 18 periods),
#                                                  # each chain waiting for the previous one
#
# Logs: <archive>/zarr/logs/<def>/. Same chain as ERA5 (sge/submit_era5_zarr.sh) and NORA3.
set -euo pipefail
REPO=${GRADPOP_REPO:-$HOME/projects/gradpop}
JOB=$REPO/sge/run_20crv3_zarr.sh

if [ "${1:-}" = all ]; then
    # one store at a time per definition: three chains side by side
    for DEF in 0606 1818 0000; do
        last=""
        for P in 1836 1851 1861 1871 1881 1891 1901 1911 1921 1931 1941 1951 1961 1971 1981 1991 2001 2011; do
            out=$(GRADPOP_ZARR_HOLD="$last" "$0" "$DEF" "$P" "${2:-4}")
            echo "$out"
            last=$(echo "$out" | awk '/^final/ {print $2}')
        done
    done
    exit 0
fi

DEF=$1; PERIOD=$2; NPARTS=${3:-4}; FROM=${4:-init}
N="c${DEF}_${PERIOD}"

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
