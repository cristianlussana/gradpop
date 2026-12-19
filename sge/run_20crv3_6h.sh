#!/bin/bash
# 20CRv3 6-hourly files (NORA3 names and units) from the 3-hourly archive:
# one SGE task = one year, all variables. Task 1 = 1836 ... 180 = 2015.
# Reads and writes Lustre only (no PSL): up to 10 tasks at a time.
#
#   qsub -t 115 sge/run_20crv3_6h.sh      # test one year first (1950)
#   qsub sge/run_20crv3_6h.sh             # then all (existing monthly files are skipped)
#
# Logs: <archive>/log/6h/run_20crv3_6h_<YYYY>_<job>.<task>.log (ends with "exit code N").
#$ -N c20crv3_6h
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
cd "$REPO" || exit 1

TASK=${SGE_TASK_ID:?SGE_TASK_ID not set (run with qsub)}
YEAR=$((1835 + TASK))
LOGDIR=$ARCHIVE/log/6h
mkdir -p "$LOGDIR" || exit 1
LOG=$LOGDIR/run_20crv3_6h_${YEAR}_${JOB_ID:-0}.${TASK}.log

python3 -m gradpop.c20crv3.sixh --task "$TASK" --archive-root "$ARCHIVE" > "$LOG" 2>&1
rc=$?
grep -q "^exit code" "$LOG" || echo "exit code $rc (python stopped without its own summary)" >> "$LOG"
exit $rc
