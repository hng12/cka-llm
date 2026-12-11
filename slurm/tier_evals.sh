#!/bin/bash
# Evaluations on the lab's priority tier (Misha), called by slurm/keeper_misha.sbatch.
#   bash slurm/tier_evals.sh [--dry-run]
# Evaluation jobs are submitted to the default tier, where an H100 is rarely free. This keeps
# SLOTS of them running on the priority tier at a time (logs/keeper-eval-slots, default 1) and
# no more: the next ones are chained behind the running ones (afterany), so a slot is refilled
# the moment an evaluation ends, and every other one stays on the default tier, where it may
# still start by itself. The chains are rebuilt from scratch at every call, most urgent first:
# final models, the main experiment's snapshots, the repetition experiment's snapshots (oldest
# first; their retention tasks before the learning-only jobs), then the snapshots of stage IV's
# runs (its final models are the result). Jobs whose name matches the regular expression in
# logs/keeper-eval-first, if that file exists, go before all of these (learning-only jobs
# excepted). Only pending jobs are changed.
dry=$1
slots=$(cat logs/keeper-eval-slots 2>/dev/null || echo 1)
# The priority tier is a fallback (user, 2026-12-10): while the default tier is starting evaluations
# (one of them began in the last IDLE seconds) none goes on the priority tier.
IDLE=3600
recent=$(sacct -u "$USER" -X -n -r gpu -q normal -S "$(date -d "-$IDLE seconds" +%Y-%m-%dT%H:%M:%S)" \
           --format=JobName%60,Start%20 | awk -v t="$(date -d "-$IDLE seconds" +%Y-%m-%dT%H:%M:%S)" \
           '$1 ~ /^olmes-/ && $2 ~ /^20/ && $2 >= t' | wc -l)
if [ "$recent" -gt 0 ]; then
    echo "default tier started $recent evaluation(s) in the last $((IDLE / 60)) min: none on the priority tier"
    slots=0
fi
DEPTH=2                 # chained evaluations per slot: enough to last until the next call
WAIT=1800               # seconds on the default tier before an evaluation may move
STAGE4='^olmes-main-(sft-lr2e-05|(cka|cka_mid|mse)-lr3e-05-c0[.]03)-s[12]@'
run() { if [ -n "$dry" ]; then echo "  would: $*"; else "$@"; fi; }
# job ids of the repetition experiment's learning-only evaluations (the trainer records each job's tasks)
learning=$(python3 -c '
import glob, json
for f in glob.glob("checkpoints/dip-*/evals.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if "learning" in r.get("args", []) and "retention" not in r.get("args", []):
            print(r.get("job"))' | tr '\n' ' ')

mapfile -t running < <(squeue -h -u "$USER" -q qos_nmi -t R -p gpu -o "%i %j" | grep -E " olmes-(dip|main)-" | cut -d" " -f1)
now=$(date +%s)
# id, name, submit time, tier of every pending evaluation that may run on the priority tier now
mapfile -t pending < <(squeue -h -u "$USER" -t PD -p gpu -o "%i %j %V %q" | grep -E " olmes-(dip|main)-" \
    | while read -r id name submitted qos; do
          # final models do not wait: they are the results (user, 2026-12-11: finals before snapshots)
          [ "$qos" = qos_nmi ] || [[ "$name" != *@* ]] || [ $(( now - $(date -d "$submitted" +%s) )) -ge $WAIT ] || continue
          echo "$id $name $submitted $qos"
      done \
    | awk -v s4="$STAGE4" -v learning=" $learning" -v first="$(cat logs/keeper-eval-first 2>/dev/null)" '{
          r = ($2 !~ /@/) ? 0 : ($2 ~ s4) ? 4 : ($2 ~ /^olmes-main-/) ? 1 : index(learning, " " $1 " ") ? 3 : 2
          if (first != "" && $2 ~ first && r != 3) r = -1
          print r, $3, $0 }' \
    | sort -k1,1n -k2,2 | cut -d" " -f3-)

declare -a last         # per slot: the job the next one waits for
for (( c = 0; c < slots; c++ )); do last[c]=${running[c]:-}; done
want=$(( slots * DEPTH ))
for (( c = 0; c < slots; c++ )); do [ -z "${last[c]}" ] && want=$(( want + 1 )); done
# While a final model is waiting, only final models go on the priority tier: a snapshot started
# there would hold the slot for over an hour when the next final arrives.
finals=0
for line in "${pending[@]}"; do read -r id name rest <<< "$line"; [[ "$name" != *@* ]] && finals=$(( finals + 1 )); done
[ "$finals" -gt 0 ] && [ "$want" -gt "$finals" ] && want=$finals
i=0
for line in "${pending[@]}"; do
    read -r id name submitted qos <<< "$line"
    if [ "$i" -lt "$want" ]; then
        c=$(( i % slots ))
        dep=${last[c]:+afterany:${last[c]}}
        current=$(squeue -h -j "$id" -o "%E" | sed 's/(null)//; s/([a-z]*)//g')
        if [ "$qos" != qos_nmi ] || [ "$current" != "$dep" ]; then
            run scontrol update jobid="$id" Dependency="$dep" && run scontrol update jobid="$id" qos=qos_nmi \
                && echo "priority tier: $name ($id)${dep:+ after ${last[c]}}"
        fi
        last[c]=$id
    elif [ "$qos" = qos_nmi ]; then          # no longer among the next ones: back to the default tier
        run scontrol update jobid="$id" Dependency= && run scontrol update jobid="$id" qos=normal \
            && echo "default tier again: $name ($id)"
    fi
    i=$(( i + 1 ))
done
echo "evaluations: ${#running[@]} running on the priority tier ($slots allowed), ${#pending[@]} waiting"
