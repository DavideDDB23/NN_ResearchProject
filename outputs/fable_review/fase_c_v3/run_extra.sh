#!/bin/zsh
# Phase C v3, the two checks of SPEC.md ("Due controlli in più", 4 December 2026): M7wgd (the phase started by the
# detector on the exit-1 probabilities) and M1h, M2h, M4h (the static cost-aware score of pilot B3). From the
# repository root:
#   python -c "import subprocess; subprocess.Popen(['caffeinate','-i','zsh','outputs/fable_review/fase_c_v3/run_extra.sh'],
#              stdout=open('outputs/fable_review/fase_c_v3/run_extra.log','w'), stderr=subprocess.STDOUT,
#              start_new_session=True)"
# The runner skips the cases whose summary already exists, so the script can be started again after a stop.
set -u
PY=/Users/ddb/miniforge3/envs/eesavings/bin/python
FC=outputs/fable_review/fase_c
OUT=outputs/fable_review/fase_c_v3
W=${WORKERS:-3}
C15=(gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness
     contrast elastic_transform pixelate jpeg_compression)
DOMS35=(); for c in $C15; do DOMS35+=($c:3 $c:5); done
DOMS3=(); for c in $C15; do DOMS3+=($c:3); done
runs() { for r in joint disjoint mixed joint_sd; do for s in 0 1 2; do echo $1/$r/seed$s; done; done; }
seed0() { for r in joint disjoint mixed joint_sd; do echo $1/$r/seed0; done; }
stamp() { echo "== $(date '+%Y-%m-%d %H:%M:%S') $* (battery: $(pmset -g batt | grep -o '[0-9]*%'))"; }

stamp trigger_calibrate
$PY $OUT/trigger_calibrate.py > $OUT/trigger_calibrate.log 2>&1
KS10=$(grep -A2 '^cifar10:' $OUT/trigger_calibrate.log | grep 'chosen kappa' | awk '{print $3}')
KS100=$(grep -A2 '^cifar100:' $OUT/trigger_calibrate.log | grep 'chosen kappa' | awk '{print $3}')
K10=$(grep -A2 '^cifar10:' $OUT/guard_calibrate.log | grep 'chosen kappa' | awk '{print $3}')
K100=$(grep -A2 '^cifar100:' $OUT/guard_calibrate.log | grep 'chosen kappa' | awk '{print $3}')
echo "start kappa: cifar10 $KS10, cifar100 $KS100; guard kappa: cifar10 $K10, cifar100 $K100"

for ds in cifar10 cifar100; do
  K=$K10; KS=$KS10; [[ $ds == cifar100 ]] && K=$K100 && KS=$KS100
  stamp extra_jump $ds
  $PY $FC/run.py --out $OUT/extra_jump --stream jump --methods M4 M7wgd M1h M2h M4h --runs $(runs $ds) \
      --domains $DOMS35 --reps 10 --gamma 0.0002 --guard-kappa $K --start-kappa $KS --workers $W
  cp $OUT/extra_jump/args.json $OUT/extra_jump/args_$ds.json
done
for ds in cifar10 cifar100; do
  K=$K10; KS=$KS10; [[ $ds == cifar100 ]] && K=$K100 && KS=$KS100
  stamp extra_return_mixed $ds
  $PY $FC/run.py --out $OUT/extra_return_$ds --stream return --methods M4 M7wgd --t0 10000 --t1 15000 --t2 15000 \
      --runs $(seed0 $ds) --domains $DOMS3 --reps 6 --gamma 0.0002 --guard-kappa $K --start-kappa $KS --workers $W
  $PY $FC/run.py --out $OUT/extra_mixed_$ds --stream mixed --methods M4 M7wgd --runs $(seed0 $ds) \
      --domains $DOMS3 --reps 6 --gamma 0.0002 --guard-kappa $K --start-kappa $KS --workers $W
done
stamp END
