#!/usr/bin/env bash
# Download CIFAR-10-C / CIFAR-100-C (Zenodo 2535967, 3555552; ~5.8 GB, MD5-checked),
# the precomputed Fast yet Safe ImageNet logits (metodj/RC-EENN; ~3.4 GB),
# and CIFAR-10.1 v6 (modestyachts/CIFAR-10.1; ~6 MB).
# Usage: bash scripts/01_setup/download_data.sh [all|cifar_c|fys|cifar101]
set -euo pipefail

which="${1:-all}"
case "$which" in
  all|cifar_c|fys|cifar101) ;;
  *) echo "Usage: bash scripts/01_setup/download_data.sh [all|cifar_c|fys|cifar101]" >&2; exit 1 ;;
esac
root="$(cd "$(dirname "$0")/../.." && pwd)/data"
mkdir -p "$root"

if [[ "$which" == "all" || "$which" == "cifar_c" ]]; then
  declare -a archives=(
    "CIFAR-10-C 2535967 56bf5dcef84df0e2308c6dcbcbbd8499"
    "CIFAR-100-C 3555552 11f0ed0f1191edbf9fa23466ae6021d3"
  )
  for entry in "${archives[@]}"; do
    read -r folder record md5 <<<"$entry"
    if [[ -s "$root/$folder/labels.npy" ]]; then
      echo "skip $folder (already extracted)"
      continue
    fi
    tar_file="$root/$folder.tar"
    if [[ ! -s "$tar_file" ]]; then
      echo "download $folder.tar"
      curl -L --fail --retry 3 -o "$tar_file.part" "https://zenodo.org/records/$record/files/$folder.tar?download=1"
      mv "$tar_file.part" "$tar_file"
    fi
    echo "check md5 of $folder.tar"
    got="$(md5 -q "$tar_file" 2>/dev/null || md5sum "$tar_file" | cut -d' ' -f1)"
    if [[ "$got" != "$md5" ]]; then
      echo "wrong md5 for $folder.tar: $got (expected $md5), deleted: run again"
      rm "$tar_file"
      exit 1
    fi
    echo "extract $folder.tar"
    tar -xf "$tar_file" -C "$root"
    rm "$tar_file"
  done
fi

if [[ "$which" == "all" || "$which" == "fys" ]]; then
  declare -a fys_files=(
    "1FZhXaSigCbzt6IzfSIGitKef0d1WehJO msdnet"
    "1ZWJZDOxRMUmj5EC04i1cJMJsh2Vc17Pt dvit"
    "16Az4vqekIIar5yfkdS_0Euo7LqlCjesH dynperc"
    "119xDvSDx-cHDH70qsgGczLDLSDrKwCHU l2wden"
  )
  for entry in "${fys_files[@]}"; do
    read -r id model <<<"$entry"
    out="$root/fys/$model/imagenet.p"
    if [[ -s "$out" ]]; then
      echo "skip $out (already present)"
      continue
    fi
    mkdir -p "$root/fys/$model"
    echo "download fys/$model/imagenet"
    gdown --quiet "$id" -O "$out"
  done
fi

if [[ "$which" == "all" || "$which" == "cifar101" ]]; then
  mkdir -p "$root/cifar10.1"
  base_url="https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets"
  for fname in cifar10.1_v6_data.npy cifar10.1_v6_labels.npy; do
    out="$root/cifar10.1/$fname"
    if [[ -s "$out" ]]; then
      echo "skip $out (already present)"
      continue
    fi
    echo "download cifar10.1/$fname"
    curl -L --fail --retry 3 -o "$out.part" "$base_url/$fname"
    mv "$out.part" "$out"
  done
fi
