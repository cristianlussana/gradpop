#!/bin/bash
# 20CRv3 (NOAA PSL) download for the bigeu box: one SGE task = one year.
# Task order: 1 = 1940 ... 76 = 2015, then 77 = 1939 ... 180 = 1836.
# Task 1 also downloads the constant fields (surface height, land mask).
# At most 3 tasks at a time (-tc 3), to be gentle with PSL's server.
#
#   qsub -t 1 sge/run_20crv3.sh        # test one task first
#   qsub sge/run_20crv3.sh             # then all (tasks already done are skipped)
#   python3 -m gradpop.c20crv3.check   # what is done, what to resubmit
#
# Logs: <archive>/log/<YYYY>/run_20crv3_<YYYY>_<job>.<task>.log (ends with "exit code N").
#$ -N c20crv3
#$ -P NVE-Flom
#$ -q research-r8.q
#$ -pe shmem-1 1
#$ -S /bin/bash
#$ -l h_rss=3G,mem_free=3G,h_data=5G,h_rt=12:00:00
#$ -t 1-180
#$ -tc 3
#$ -o /dev/null
#$ -e /dev/null

REPO=$HOME/projects/gradpop
ARCHIVE=/lustre/storeB/project/metkl/klinogrid/archive/20crv3/original_bigeu

source "$HOME/etc/profile_rhel8_python.sh" > /dev/null 2>&1
cd "$REPO" || exit 1

TASK=${SGE_TASK_ID:?SGE_TASK_ID not set (run with qsub)}
YEAR=$(python3 -m gradpop.c20crv3.download --print-year --task "$TASK") || exit 1
LOGDIR=$ARCHIVE/log/$YEAR
mkdir -p "$LOGDIR" || exit 1
LOG=$LOGDIR/run_20crv3_${YEAR}_${JOB_ID:-0}.${TASK}.log

KINDS="sfc plev"
if [ "$TASK" -eq 1 ]; then
    KINDS="const sfc plev"
fi

python3 -m gradpop.c20crv3.download --task "$TASK" --kinds $KINDS \
    --archive-root "$ARCHIVE" --no-log-file > "$LOG" 2>&1
rc=$?
grep -q "^exit code" "$LOG" || echo "exit code $rc (python stopped without its own summary)" >> "$LOG"
exit $rc
