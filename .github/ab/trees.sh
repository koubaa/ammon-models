# TEMP: check out the pre-#32 and main trees, each with its own Ammon and Goldy
# pins, beside this branch's, and build all three. Run from this branch's
# ammon-models directory after its assets are fetched.
# usage: trees.sh <cargo feature>
set -eu
feature=$1
here=$(pwd)
for pair in pre32:4f2d3217 main:ba7a020c; do
  name=${pair%%:*}
  rev=${pair#*:}
  root=/tmp/ab/$name
  mkdir -p "$root"
  git worktree add -q --detach "$root/ammon-models" "$rev"
  git show "$rev:.github/pins.env" > "$root/pins.env"
  . "$root/pins.env"
  git clone -q https://github.com/koubaa/ammon "$root/ammon"
  git -C "$root/ammon" fetch -q origin "$AMMON_SHA"
  git -C "$root/ammon" checkout -q "$AMMON_SHA"
  git clone -q https://github.com/koubaa/goldy "$root/goldy"
  git -C "$root/goldy" fetch -q origin "$GOLDY_SHA"
  git -C "$root/goldy" checkout -q "$GOLDY_SHA"
  rm -rf "$root/ammon-models/models/llama3/models" "$root/ammon-models/models/smollm2/assets"
  ln -s "$here/models/llama3/models" "$root/ammon-models/models/llama3/models"
  ln -s "$here/models/smollm2/assets" "$root/ammon-models/models/smollm2/assets"
  (cd "$root/ammon-models" && cargo test --release -p inkling-goldy -p llama3-goldy -p smollm2-goldy --features "$feature" --no-run)
  echo "$name: ammon-models $rev ammon $AMMON_SHA goldy $GOLDY_SHA"
done
cargo test --release -p inkling-goldy -p llama3-goldy -p smollm2-goldy --features "$feature" --no-run
