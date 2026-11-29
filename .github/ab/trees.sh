# TEMP: check out five complete trees side by side, each with its own Ammon and
# Goldy, and build every test target of all three model crates in each. Run from
# this branch's ammon-models directory after its assets are fetched; the trees
# share those assets through symlinks.
# usage: [TREES="a b"] trees.sh <cargo feature>
set -eu
feature=$1
here=$(pwd)
pre32=4f2d32172a6b1034159eb82c7db3cadf1a20a2e2
main=ba7a020c7f52508e9cb13a84b5465874de01d969
ammon_main=dc2615e2ec93fefd4fb6e72b772cdad926583ebb
goldy_main_pin=3068f1cc6f80a3edf4f0d88ce92e954a65096409
goldy_379=4ff333eb99efbcdc4e283b2761664235d981e1a9
goldy_now=5412eb3d079042e874763c05ca1326c0e13354bc
goldy_394=4cb0f96acc1f4c1d0ab6f8efed1259b22a0a4ea4

mkdir -p /tmp/ab/src
git clone -q https://github.com/koubaa/ammon /tmp/ab/src/ammon
git clone -q https://github.com/koubaa/goldy /tmp/ab/src/goldy
git -C /tmp/ab/src/ammon fetch -q origin ce6f13f64ec5dbeecbc8df74325193d9c68b6ff9 "$ammon_main"
git -C /tmp/ab/src/goldy fetch -q origin f1139f9dc899766fd9c52a391823b7bdb7f383c3 \
  "$goldy_main_pin" "$goldy_379" "$goldy_now" "$goldy_394"

# name, ammon-models commit, Ammon commit ("pin" reads that commit's pins.env), Goldy commit
for spec in \
  "pre32 $pre32 pin pin" \
  "main $main pin pin" \
  "goldy-379 $main $ammon_main $goldy_379" \
  "goldy-now $main $ammon_main $goldy_now" \
  "goldy-394 $main $ammon_main $goldy_394"; do
  set -- $spec
  name=$1 rev=$2 ammon=$3 goldy=$4
  case " ${TREES:-$name} " in *" $name "*) ;; *) continue ;; esac
  root=/tmp/ab/$name
  mkdir -p "$root"
  git worktree add -q --detach "$root/ammon-models" "$rev"
  AMMON_SHA= GOLDY_SHA=
  . "$root/ammon-models/.github/pins.env"
  [ "$ammon" = pin ] && ammon=$AMMON_SHA
  [ "$goldy" = pin ] && goldy=$GOLDY_SHA
  git -C /tmp/ab/src/ammon worktree add -q --detach "$root/ammon" "$ammon"
  git -C /tmp/ab/src/goldy worktree add -q --detach "$root/goldy" "$goldy"
  rm -rf "$root/ammon-models/models/llama3/models" "$root/ammon-models/models/smollm2/assets"
  ln -s "$here/models/llama3/models" "$root/ammon-models/models/llama3/models"
  ln -s "$here/models/smollm2/assets" "$root/ammon-models/models/smollm2/assets"
  line="TREE $name ammon-models=$(git -C "$root/ammon-models" rev-parse HEAD) ammon=$(git -C "$root/ammon" rev-parse HEAD) goldy=$(git -C "$root/goldy" rev-parse HEAD)"
  echo "$line" | tee -a /tmp/ab-trees.txt
  if ! (cd "$root/ammon-models" && cargo test --release -p inkling-goldy -p llama3-goldy -p smollm2-goldy \
    --features "$feature" --no-run) > "/tmp/ab-build-$name.txt" 2>&1; then
    cat "/tmp/ab-build-$name.txt"
    echo "BUILD FAILED $name"
    exit 1
  fi
  echo "BUILT $name"
done
