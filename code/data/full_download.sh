#!/bin/bash
# Download full DeepSense zips (range extraction is throttled by Dropbox), verify, extract only
# CSV + mmWave power + GPS (+ small resources) into ${DCN_ROOT}\data\raw\scenarioN.
# Zips are kept (originals are on Dropbox); big ones stored on F: to save space on E:.
set -u
EXTRACT=${DCN_ROOT}/code/data/extract_local.py
declare -A URL DEST
URL[32]="<download link from deepsense6g.net>"; DEST[32]=${DCN_ROOT}/data/zips
URL[33]="<download link from deepsense6g.net>"; DEST[33]=${DCN_ROOT}/data/zips
URL[34]="<download link from deepsense6g.net>"; DEST[34]=${DCN_ROOT}/data/zips
URL[31]="<download link from deepsense6g.net>"; DEST[31]=${DCN_ROOT}/data/zips
URL[9]="<download link from deepsense6g.net>"; DEST[9]=${DCN_ROOT}/data/zips
mkdir -p ${DCN_ROOT}/data/zips
for sc in 32 33 34 31 9; do
  f=${DEST[$sc]}/scenario$sc.zip
  echo "== sc$sc start $(date)"
  for a in 1 2 3 4 5 6; do
    curl -sL --retry 10 --retry-delay 10 -C - -o "$f" "${URL[$sc]}" && break
    echo "curl retry $a"; sleep 20
  done
  ls -l "$f"
  python -I "$EXTRACT" "$f" $sc && sha256sum "$f" >> ${DCN_ROOT}/data/zips/SHA256SUMS.txt
  echo "== sc$sc done $(date)"
done
echo FULL_DONE
