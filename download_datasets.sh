#!/bin/bash
# Downloads the datasets for the Diagnosis-Aware QLDPC paper.
# Run from Terminal:   bash download_datasets.sh
set -u
cd "$(dirname "$0")" || exit 1
mkdir -p datasets/pneumoniamnist datasets/brisc2025 datasets/vindr-cxr

# ---------- 1. PneumoniaMNIST (MedMNIST+), open access, about 315 MB ----------
BASE="https://zenodo.org/records/10519652/files"

md5_of() {
  if command -v md5 >/dev/null 2>&1; then md5 -q "$1"; else md5sum "$1" | cut -d' ' -f1; fi
}

fetch() {
  name="$1"; want="$2"; out="datasets/pneumoniamnist/$name"
  if [ -f "$out" ] && [ "$(md5_of "$out")" = "$want" ]; then
    echo "OK (already downloaded): $name"; return 0
  fi
  echo "Downloading $name ..."
  if ! curl -L --fail --retry 3 -o "$out" "$BASE/$name?download=1"; then
    echo "FAILED to download: $name"; return 1
  fi
  got="$(md5_of "$out")"
  if [ "$got" = "$want" ]; then
    echo "OK (checksum verified): $name"
  else
    echo "CHECKSUM MISMATCH: $name  expected $want  got $got"; return 1
  fi
}

echo "== PneumoniaMNIST =="
fetch pneumoniamnist.npz     28209eda62fecd6e6a2d98b1501bb15f
fetch pneumoniamnist_64.npz  8f4eceb4ccffa70c672198ea285246c6
fetch pneumoniamnist_128.npz 05b46931834c231683c68f40c47b2971
fetch pneumoniamnist_224.npz d6a3c71de1b945ea11211b03746c1fe1

# ---------- 2. BRISC 2025 (Kaggle), needs your Kaggle account ----------
echo
echo "== BRISC 2025 =="
if command -v kaggle >/dev/null 2>&1; then
  kaggle datasets download -d briscdataset/brisc2025 -p datasets/brisc2025 --unzip \
    || echo "Kaggle download failed. Check that your Kaggle API token is set up (see README_DATASETS.md)."
else
  echo "Kaggle tool not found. See README_DATASETS.md, section 2, for the two ways to get this dataset."
fi

# ---------- 3. VinDr-CXR (PhysioNet), needs approved access ----------
echo
echo "== VinDr-CXR =="
echo "This dataset cannot be downloaded automatically. See README_DATASETS.md, section 3."

echo
echo "Done. Files are in the datasets/ folder."
