#!/bin/bash
# 20CRv3 archive quality check, part B: one SGE task = one decade.
# Task 1 = 1836-1845, 2 = 1846-1855, ..., 18 = 2006-2015 (reads Lustre only, no PSL).
#
#   python3 -m gradpop.c20crv3.qc markers   # part A first (seconds, interactive)
#   qsub -t 18 sge/run_20crv3_qc.sh         # test one decade
#   qsub sge/run_20crv3_qc.sh               # all 18 decades
#   python3 -m gradpop.c20crv3.qc merge     # then: summary + report in <archive>/qc/
#
# Logs: <archive>/log/qc/run_20crv3_qc_<Y0>_<job>.<task>.log (ends with "exit code N").
#$ -N c20crv3qc
#$ -P NVE-Flom
#$ -q research-r8.q
#$ -pe shmem-1 1
#$ -S /bin/bash
#$ -l h_rss=3G,mem_free=3G,h_data=5G,h_rt=03:00:00
#$ -t 1-18
#$ -tc 10
#$ -o /dev/null
#$ -e /dev/null

REPO=$HOME/projects/gradpop
ARCHIVE=/lustre/storeB/project/metkl/klinogrid/archive/20crv3/original_bigeu

source "$HOME/etc/profile_rhel8_python.sh" > /dev/null 2>&1
cd "$REPO" || exit 1

TASK=${SGE_TASK_ID:?SGE_TASK_ID not set (run with qsub)}
Y0=$((1836 + 10 * (TASK - 1)))
LOGDIR=$ARCHIVE/log/qc
mkdir -p "$LOGDIR" || exit 1
LOG=$LOGDIR/run_20crv3_qc_${Y0}_${JOB_ID:-0}.${TASK}.log

python3 -m gradpop.c20crv3.qc --archive-root "$ARCHIVE" part --task "$TASK" > "$LOG" 2>&1
rc=$?
grep -q "^exit code" "$LOG" || echo "exit code $rc (python stopped without its own summary)" >> "$LOG"
exit $rc
