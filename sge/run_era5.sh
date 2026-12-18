#!/bin/bash
# ERA5 (Copernicus CDS) for the bigeu box, as user senorge2.
# One SGE task = one kind x 3-year block (same tasks as the archive run):
#   tasks  1-29: sfc  1940-42, 1943-45, ..., 2024-26
#   tasks 30-58: plev, same years
# At most 3 tasks at a time (-tc 3): the CDS queue, not PPI, is the limit.
# Finished months are skipped, so resubmitting is always safe.
#
#   python3 -m gradpop.era5.download --task 58 --print-task   # what task 58 does
#   qsub -t 58 sge/run_era5.sh                                # one task
#   qsub sge/run_era5.sh                                      # all (done months skipped)
#   python3 -m gradpop.era5.check                             # status, resubmit lines
#   python3 -m gradpop.era5.download --kind const             # z, lsm (once)
#
# Logs: /lustre/storeB/project/metkl/senorge2/log/cds_era5/era5_bigeu.o<job>.<task>
#$ -N era5_bigeu
#$ -P Datakvalitet_og_romlig_analyse
#$ -q research-r8.q
#$ -pe shmem-1 1
#$ -S /bin/bash
#$ -l h_rss=5G,mem_free=5G,h_data=10G,h_rt=72:00:00
#$ -t 1-58
#$ -tc 3
#$ -o /lustre/storeB/project/metkl/senorge2/log/cds_era5/
#$ -j y

REPO=$HOME/projects/gradpop

source "$HOME/etc/profile_rhel8_python.sh" era5 > /dev/null 2>&1
export MALLOC_ARENA_MAX=2            # keep virtual memory (h_data) low with threads
cd "$REPO" || exit 1

TASK=${SGE_TASK_ID:?SGE_TASK_ID not set (run with qsub)}
echo "task $TASK job ${JOB_ID:-0} on $(hostname) at $(date):" \
     "$(python3 -m gradpop.era5.download --task "$TASK" --print-task)"
python3 -m gradpop.era5.download --task "$TASK" --jobs 1
rc=$?
echo "task $TASK ended at $(date) with exit code $rc"
exit $rc
