#!/usr/bin/env bash
# Packs a release build into dist/fzr-VERSION-TARGET.tar.gz, then unpacks it
# again and tries what came out.
#   package.sh TARGET
set -euo pipefail

target="${1:?usage: package.sh TARGET}"
root="$(cd "$(dirname "$0")/.." && pwd)"
version="$("$root/scripts/version.sh")"
name="fzr-$version-$target"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/in/$name" "$work/out/files/src" "$root/dist"
cp "${CARGO_TARGET_DIR:-$root/target}/$target/release/fzr" \
  "$root/README.md" "$root/LICENSE" "$root/NOTICE" "$work/in/$name/"
tar -C "$work/in" -czf "$root/dist/$name.tar.gz" "$name"

tar -C "$work/out" -xzf "$root/dist/$name.tar.gz"
fzr="$work/out/$name/fzr"
[ "$("$fzr" --version)" = "$version" ]
[ "$(printf 'src/lib.rs\nsrc/main.rs\nREADME.md\n' | "$fzr" --filter 'smain')" = src/main.rs ]
for shell in bash zsh fish; do
  "$fzr" "--$shell" | grep fzr > /dev/null
done
echo "dist/$name.tar.gz"
