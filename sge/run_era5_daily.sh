#!/bin/bash
# ERA5 daily files (0606, 1818, 0000; sfc + pl) from the 6-hourly archive, as senorge2.
# One SGE task = one month: task 1 = 1940-01, task 1043 = 2026-11.
# Existing daily files are skipped, so resubmitting is safe.
#
#   python3 -m gradpop.era5.daily --task 961 --print-task     # which month task 961 is
#   qsub -t 961 sge/run_era5_daily.sh                         # one month (test)
#   qsub sge/run_era5_daily.sh                                # all months
#
# Output: /lustre/storeB/project/metkl/senorge2/archive/era5/original_bigeu/daily/
# Logs:   /lustre/storeB/project/metkl/senorge2/log/cds_era5/era5_daily.o<job>.<task>
#$ -N era5_daily
#$ -P Datakvalitet_og_romlig_analyse
#$ -q research-r8.q
#$ -pe shmem-1 1
#$ -S /bin/bash
#$ -l h_rss=4G,mem_free=4G,h_data=8G,h_rt=06:00:00
#$ -t 1-1043
#$ -tc 20
#$ -o /lustre/storeB/project/metkl/senorge2/log/cds_era5/
#$ -j y

REPO=$HOME/projects/gradpop

source "$HOME/etc/profile_rhel8_python.sh" era5 > /dev/null 2>&1
export MALLOC_ARENA_MAX=2
export OMP_NUM_THREADS=1
cd "$REPO" || exit 1

TASK=${SGE_TASK_ID:?SGE_TASK_ID not set (run with qsub)}
echo "task $TASK job ${JOB_ID:-0} on $(hostname) at $(date):" \
     "$(python3 -m gradpop.era5.daily --task "$TASK" --print-task)"
python3 -m gradpop.era5.daily --task "$TASK"
rc=$?
echo "task $TASK ended at $(date) with exit code $rc"
exit $rc
