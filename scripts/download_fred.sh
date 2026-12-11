#!/usr/bin/env bash
# Download a subset of FRED (official HF repo GabrieleMagrini/FRED, Apache-2.0).
# Keeps events.hdf5 + annotations (+ RGB for test sequences); keeps the pre-rendered event frames (PNG, 33 ms windows) rendered by the FRED authors from the raw stream.
set -euo pipefail
cd "$(dirname "$0")/../data/fred"
mkdir -p train test
TRAIN="0 2 6 10 35 36 52 53 57 58 62 67 71 76 78 95 96 99 107 108 132 177 218 225"
TEST="21 64 65 110 111 115 219 230"
get() { # split id
  local sp=$1 id=$2
  [ -f "$sp/$id/.done" ] && return
  wget -q -c "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main/$sp/$id.zip" -O "$sp/$id.zip"
  if [ "$sp" = train ]; then
    unzip -q -o "$sp/$id.zip" -d "$sp" -x "*/RGB/*" "*.tmp_index" "*/Event/events.hdf5"
  else
    unzip -q -o "$sp/$id.zip" -d "$sp" -x "*.tmp_index"
  fi
  rm -f "$sp/$id.zip"
  touch "$sp/$id/.done"; echo "done $sp/$id $(du -sh "$sp/$id" | cut -f1)"
}
export -f get
# 3 parallel connections (Hugging Face throttles per connection)
{ for i in $TEST; do echo "test $i"; done; for i in $TRAIN; do echo "train $i"; done; } | xargs -P 3 -L 1 bash -c 'set -euo pipefail; get "$0" "$1"'
echo ALL_DONE
