#!/bin/zsh
# Phase C v3 (outputs/fable_review/fase_c_v3/SPEC.md): the online jobs again, with three disjoint pools of images, the
# holdout of the restart decided by image and no clip on lambda (fixes of 4 December 2026). From the repository root:
#   python -c "import subprocess; subprocess.Popen(['caffeinate','-i','zsh','outputs/fable_review/fase_c_v3/run_v3.sh'],
#              stdout=open('outputs/fable_review/fase_c_v3/run_v3.log','w'), stderr=subprocess.STDOUT,
#              start_new_session=True)"
# The runner skips the cases whose summary already exists, so the script can be started again after a stop.
set -u
PY=/Users/ddb/miniforge3/envs/eesavings/bin/python
FC=outputs/fable_review/fase_c
OUT=outputs/fable_review/fase_c_v3
W=${WORKERS:-3}
C15=(gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness
     contrast elastic_transform pixelate jpeg_compression)
EXTRA=(speckle_noise gaussian_blur spatter saturate)
DOMS35=(); for c in $C15; do DOMS35+=($c:3 $c:5); done
DOMS3=(); for c in $C15; do DOMS3+=($c:3); done
DOMSX=(); for c in $EXTRA; do DOMSX+=($c:3 $c:5); done
ALL=(); for d in cifar10 cifar100; do for r in joint disjoint mixed joint_sd; do for s in 0 1 2; do ALL+=($d/$r/seed$s); done; done; done
seed0() { for r in joint disjoint mixed joint_sd; do echo $1/$r/seed0; done; }
stamp() { echo "== $(date '+%Y-%m-%d %H:%M:%S') $* (battery: $(pmset -g batt | grep -o '[0-9]*%'))"; }

stamp guard_calibrate
$PY $FC/guard_calibrate.py > $OUT/guard_calibrate.log 2>&1
K10=$(grep -A2 '^cifar10:' $OUT/guard_calibrate.log | grep 'chosen kappa' | awk '{print $3}')
K100=$(grep -A2 '^cifar100:' $OUT/guard_calibrate.log | grep 'chosen kappa' | awk '{print $3}')
echo "guard kappa: cifar10 $K10, cifar100 $K100"

stamp main
$PY $FC/run.py --out $OUT/main --stream jump --methods M1 M2 M4 M7 M7w M8 M8c --runs $ALL --domains $DOMS35 \
    --reps 10 --gamma 0.0002 --workers $W

stamp confirm
$PY $FC/run.py --out $OUT/confirm --stream jump --methods M1 M2 M4 M7w M8c --runs $ALL --domains $DOMSX \
    --reps 10 --gamma 0.0002 --workers $W

stamp variants
$PY $FC/run.py --out $OUT/variants --stream jump --methods M4 M5 M6 M7 M7f M7c M7t \
    --runs $(seed0 cifar10) $(seed0 cifar100) --domains $DOMS3 --reps 6 --gamma 0.0002 --workers $W

for ds in cifar10 cifar100; do
  K=$K10; [[ $ds == cifar100 ]] && K=$K100
  stamp guard $ds kappa $K
  $PY $FC/run.py --out $OUT/guard_jump_$ds --stream jump --methods M4 M7w M7wg --runs $(seed0 $ds) \
      --domains $DOMS3 --reps 6 --gamma 0.0002 --guard-kappa $K --workers $W
  $PY $FC/run.py --out $OUT/guard_return_$ds --stream return --methods M4 M7w M7wg --t0 10000 --t1 15000 --t2 15000 \
      --runs $(seed0 $ds) --domains $DOMS3 --reps 6 --gamma 0.0002 --guard-kappa $K --workers $W
  $PY $FC/run.py --out $OUT/guard_mixed_$ds --stream mixed --methods M4 M7w M7wg --runs $(seed0 $ds) \
      --domains $DOMS3 --reps 6 --gamma 0.0002 --guard-kappa $K --workers $W
done
stamp END
