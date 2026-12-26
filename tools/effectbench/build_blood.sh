#!/bin/bash
# Builds the Blood variant of an effect: the Rust code before the rewrite
# (commit BASE) with its hot kernels replaced by the ones in blood/.
#
#   tools/effectbench/build_blood.sh 86 WORK_DIR
#
# WORK_DIR/tree is a checkout of BASE with blood/effects/86_*/hybrid.patch applied
# (edit it there, then `git -C WORK_DIR/tree diff > blood/effects/86_*/hybrid.patch`;
# an existing tree is kept as it is), WORK_DIR/lib receives the libraries for
#   bench.py --old OLD --new WORK_DIR/lib --only 86 [--verify]
set -eu
BASE=${BLOOD_BASE:-0b223c4}
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mkdir -p "$2" && cd "$2" && pwd)
src=$(echo "$root"/blood/effects/"$1"_*)
effect=$(sed -n 's/^ *name: "\(.*\)"/\1/p' "$src/package.blood")
if [ ! -d "$work/tree" ]; then
    git -C "$root" worktree prune
    git -C "$root" worktree add --detach "$work/tree" "$BASE" >/dev/null 2>&1
    patch="$src/${BLOOD_PATCH:-hybrid.patch}"
    [ ! -s "$patch" ] || git -C "$work/tree" apply "$patch"
fi
mkdir -p "$work/lib"
(cd "$root/blood" && blood build "$effect" --emit cdylib --opt 3 -o "$work/lib/libblood_$effect.so")
cd "$work/tree"
# Only the final library needs the Blood link flags. Reuse dependency builds.
target=${BLOOD_TARGET_DIR:-"$work/target"}
CARGO_TARGET_DIR="$target" cargo rustc --release --locked -p "${effect}_ffi" --lib -- \
    -L "$work/lib" -l "dylib=blood_$effect" -C "link-arg=-Wl,-rpath,$work/lib"
cp "$target/release/lib${effect}_ffi.so" "$work/lib/"
