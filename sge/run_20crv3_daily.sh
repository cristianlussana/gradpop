#!/bin/bash
# 20CRv3 daily files (0606, 1818, 0000; sfc + pl) from the 6-hourly files:
# one SGE task = one year (12 months). Task 1 = 1836 ... 180 = 2015.
# Needs the 6-hourly files of the year and of the neighbouring months
# (sge/run_20crv3_6h.sh first). Existing daily files are skipped.
#
#   qsub -t 115 sge/run_20crv3_daily.sh     # one year (1950) to test
#   qsub sge/run_20crv3_daily.sh            # all years
#
# Output: <archive>/daily/<def>/<sfc|pl>/YYYY/20crv3_daily_<def>_<kind>_YYYYMM.nc
# Logs:   <archive>/log/daily/run_20crv3_daily_<YYYY>_<job>.<task>.log (ends with "exit code N")
#$ -N c20crv3_daily
#$ -P NVE-Flom
#$ -q research-r8.q
#$ -pe shmem-1 1
#$ -S /bin/bash
#$ -l h_rss=3G,mem_free=3G,h_data=5G,h_rt=06:00:00
#$ -t 1-180
#$ -tc 10
#$ -o /dev/null
#$ -e /dev/null

REPO=$HOME/projects/gradpop
ARCHIVE=/lustre/storeB/project/metkl/klinogrid/archive/20crv3/original_bigeu

source "$HOME/etc/profile_rhel8_python.sh" > /dev/null 2>&1
export MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=1
cd "$REPO" || exit 1

TASK=${SGE_TASK_ID:?SGE_TASK_ID not set (run with qsub)}
YEAR=$((1835 + TASK))
LOGDIR=$ARCHIVE/log/daily
mkdir -p "$LOGDIR" || exit 1
LOG=$LOGDIR/run_20crv3_daily_${YEAR}_${JOB_ID:-0}.${TASK}.log

python3 -m gradpop.c20crv3.daily --task "$TASK" --archive-root "$ARCHIVE" > "$LOG" 2>&1
rc=$?
grep -q "^exit code" "$LOG" || echo "exit code $rc (python stopped without its own summary)" >> "$LOG"
exit $rc
