#!/usr/bin/env bash
# Run all online simulations reported in the final document:
#   1. Calibrate TV guard and start-detector thresholds on clean streams (outputs/online/detectors.json)
#   2. step_shift         (24 nets, 15 standard corruptions, sev 3 & 5, 10 reps: M1 M2 M4 M4h M7w M7wgd M8c)
#   3. extra_corruptions  (24 nets, 4 extra corruptions, sev 3 & 5, 10 reps: M1 M2 M4 M7w M8c)
#   4. return_to_clean    (seed 0, 15 standard corruptions, sev 3, 6 reps: M4 M7w M7wg M7wgd)
#   5. mixed_corruptions  (seed 0, 15 standard corruptions, sev 3, 6 reps: M4 M7w M7wg M7wgd)
# Skips already-completed cases. Usage: bash scripts/04_online/run_all_online.sh
set -euo pipefail

PY="${PY:-python}"
W="${WORKERS:-3}"
OUT="outputs/online"

C15=(gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness
     contrast elastic_transform pixelate jpeg_compression)
EXTRA=(speckle_noise gaussian_blur spatter saturate)
DOMS35=(); for c in "${C15[@]}"; do DOMS35+=("$c:3" "$c:5"); done
DOMS3=(); for c in "${C15[@]}"; do DOMS3+=("$c:3"); done
DOMSX=(); for c in "${EXTRA[@]}"; do DOMSX+=("$c:3" "$c:5"); done

$PY scripts/04_online/calibrate_detectors.py --out "$OUT/detectors.json"
read -r KG10 KS10 KG100 KS100 < <($PY -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(d["cifar10"]["guard_kappa"], d["cifar10"]["start_kappa"], d["cifar100"]["guard_kappa"], d["cifar100"]["start_kappa"])
' "$OUT/detectors.json")

for ds in cifar10 cifar100; do
  if [[ "$ds" == "cifar10" ]]; then KG="$KG10"; KS="$KS10"; else KG="$KG100"; KS="$KS100"; fi
  ALL=(); for r in joint disjoint mixed joint_sd; do for s in 0 1 2; do ALL+=("$ds/$r/seed$s"); done; done
  SEED0=(); for r in joint disjoint mixed joint_sd; do SEED0+=("$ds/$r/seed0"); done

  $PY scripts/04_online/run_online.py --out "$OUT/step_shift" --stream jump \
      --methods M1 M2 M4 M4h M7w M7wgd M8c --runs "${ALL[@]}" --domains "${DOMS35[@]}" \
      --reps 10 --gamma 0.0002 --guard-kappa "$KG" --start-kappa "$KS" --workers "$W"

  $PY scripts/04_online/run_online.py --out "$OUT/extra_corruptions" --stream jump \
      --methods M1 M2 M4 M7w M8c --runs "${ALL[@]}" --domains "${DOMSX[@]}" \
      --reps 10 --gamma 0.0002 --workers "$W"

  $PY scripts/04_online/run_online.py --out "$OUT/return_to_clean" --stream return \
      --methods M4 M7w M7wg M7wgd --t0 10000 --t1 15000 --t2 15000 \
      --runs "${SEED0[@]}" --domains "${DOMS3[@]}" \
      --reps 6 --gamma 0.0002 --guard-kappa "$KG" --start-kappa "$KS" --workers "$W"

  $PY scripts/04_online/run_online.py --out "$OUT/mixed_corruptions" --stream mixed \
      --methods M4 M7w M7wg M7wgd \
      --runs "${SEED0[@]}" --domains "${DOMS3[@]}" \
      --reps 6 --gamma 0.0002 --guard-kappa "$KG" --start-kappa "$KS" --workers "$W"
done
