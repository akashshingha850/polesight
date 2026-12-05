#!/usr/bin/env bash
# gh-release-sync: keep large git-ignored files on a GitHub release, one zip per folder ("set"),
# split into parts under the 2 GiB asset cap, checked with sha256 on every download.
#
#   gh-release-sync.sh [status]              per set: files here? on the release? checksums match?
#   gh-release-sync.sh push SET... | --new   zip the git-ignored files of SET and upload them (replaces the old copy);
#                                            --new = every set with files here that the release does not have yet
#   gh-release-sync.sh pull SET... | --all   download, join the parts, unzip in place, verify the checksums;
#                                            --all = every set on the release that is missing or differs here
#   gh-release-sync.sh verify [SET...]       check local files against the committed checksums (no network)
#
# Tracked in git (commit both):  $SYNC_DIR/sets.txt         one folder per line, # for comments
#                                $SYNC_DIR/<set>.sha256     written by push, checked by pull and verify
# Env: SYNC_DIR (artifacts)  SYNC_TAG (artifacts)  SYNC_REPO (owner/name, default: this repo)  SYNC_PART_MB (1900)
#      SYNC_EXCLUDE (extended regex of paths that are never uploaded, e.g. 'answer_key\.csv$|/private/')
#      TMPDIR (staging area: needs the size of the largest set free)
# Needs: git, gh (gh auth login), zip, unzip, sha256sum or shasum. bash 3.2+ on macOS or Linux; Git Bash or WSL on Windows.
# Limits: file names must not contain newlines; folder a/b and a folder named a__b map to the same asset name.
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel); cd "$ROOT"
DIR=${SYNC_DIR:-artifacts}
LIST=$DIR/sets.txt
TAG=${SYNC_TAG:-artifacts}
PART_MB=${SYNC_PART_MB:-1900}
EXCLUDE=${SYNC_EXCLUDE:-}
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT

say(){ printf '\033[1;36m[sync]\033[0m %s\n' "$*"; }
die(){ printf '\033[1;31m[sync] %s\033[0m\n' "$*" >&2; exit 1; }
if command -v sha256sum >/dev/null; then SHA=sha256sum; else SHA='shasum -a 256'; fi
sha(){ $SHA "$@"; }
for c in git gh zip unzip; do command -v "$c" >/dev/null || die "needs $c"; done
[ -f "$LIST" ] || die "no $LIST: list one folder per line"
REPO=${SYNC_REPO:-$(gh repo view --json nameWithOwner -q .nameWithOwner)}

sets(){ grep -vE '^[[:space:]]*(#|$)' "$LIST" | sed 's#/*$##'; }
name(){ printf '%s' "${1%/}" | sed 's#/#__#g'; }                    # exp/fi2 -> exp__fi2
sums(){ printf '%s/%s.sha256' "$DIR" "$(name "$1")"; }
files(){                                                            # the git-ignored files of a set
  local f; f=$(git ls-files --others --ignored --exclude-standard -- "$1")
  if [ -n "$EXCLUDE" ] && [ -n "$f" ]; then printf '%s\n' "$f" | grep -vE "$EXCLUDE" || true; else printf '%s' "$f"; fi
}
assets(){ gh release view "$TAG" -R "$REPO" --json assets -q '.assets[].name' 2>/dev/null || true; }
set_assets(){                                                       # $1 set, $2 asset list
  local re; re=$(name "$1" | sed 's/[][\.*^$+?(){}|]/\\&/g')
  grep -E "^$re\.zip(\.[a-z]+)?$" <<<"$2" || true
}
matches(){ [ -f "$(sums "$1")" ] && sha -c "$(sums "$1")" >/dev/null 2>&1; }

verify_set(){
  local s=$1 f; f=$(sums "$s")
  [ -f "$f" ] || { say "$s: no $f (push writes it)"; return 1; }
  if matches "$s"; then say "$s: $(wc -l < "$f" | tr -d ' ') files, checksums match"; return 0; fi
  say "$s: checksums differ:"; sha -c "$f" 2>/dev/null | grep -v ': OK$' | sed 's/^/    /' >&2 || true; return 1
}

push_set(){
  local s=$1 n tmp list old a
  [ -d "$s" ] || die "no folder $s"
  n=$(name "$s"); tmp="$STAGE/$n"; list=$(files "$s")
  [ -n "$list" ] || { say "$s: no git-ignored files here, nothing to upload"; return 0; }
  mkdir -p "$tmp"
  printf '%s\n' "$list" | tr '\n' '\0' | xargs -0 $SHA > "$STAGE/$n.sha256"
  say "$s: zipping $(printf '%s\n' "$list" | wc -l | tr -d ' ') files"
  printf '%s\n' "$list" | zip -q -1 "$tmp/$n.zip" -@                # paths from the repo root: pull unzips in place
  if [ "$(wc -c < "$tmp/$n.zip")" -gt $((PART_MB * 1024 * 1024)) ]; then
    split -b "${PART_MB}M" -a 2 "$tmp/$n.zip" "$tmp/$n.zip." && rm "$tmp/$n.zip"   # .aa .ab ... sort in order
  fi
  old=$(set_assets "$s" "$(assets)")
  say "$s: uploading $(du -sh "$tmp" | cut -f1) in $(ls "$tmp" | wc -l | tr -d ' ') asset(s)"
  gh release upload "$TAG" "$tmp"/* -R "$REPO" --clobber >/dev/null
  for a in $old; do [ -e "$tmp/$a" ] || gh release delete-asset "$TAG" "$a" -R "$REPO" -y >/dev/null; done
  mkdir -p "$DIR"; mv "$STAGE/$n.sha256" "$(sums "$s")"
  rm -rf "$tmp"
  say "$s: uploaded; commit $(sums "$s")"
}

pull_set(){
  local s=$1 n tmp
  n=$(name "$s"); tmp="$STAGE/$n"; mkdir -p "$tmp"
  [ -n "$(set_assets "$s" "$(assets)")" ] || die "$s is not on release '$TAG'"
  say "$s: downloading"
  gh release download "$TAG" -R "$REPO" -D "$tmp" -p "$n.zip*" >/dev/null
  [ -f "$tmp/$n.zip" ] || cat "$tmp/$n.zip".* > "$tmp/$n.zip"
  unzip -q -o "$tmp/$n.zip" -d "$ROOT"
  rm -rf "$tmp"
  if [ -f "$(sums "$s")" ]; then verify_set "$s" || die "$s: checksum mismatch after download"
  else say "$s: unzipped (no $(sums "$s") to check against)"; fi
}

status(){
  local a s here rel chk
  a=$(assets)
  say "release '$TAG' on $REPO"
  printf '  %-5s %-8s %-9s %s\n' here release checksum set
  for s in $(sets); do
    here=-; [ -z "$(files "$s")" ] || here=yes
    rel=-;  [ -z "$(set_assets "$s" "$a")" ] || rel=yes
    chk=-;  if [ -f "$(sums "$s")" ]; then if matches "$s"; then chk=ok; else chk=differs; fi; fi
    printf '  %-5s %-8s %-9s %s\n' "$here" "$rel" "$chk" "$s"
  done
}

cmd=${1:-status}; shift || true
case "$cmd" in
  status) status;;
  verify)
    [ $# -gt 0 ] || set -- $(sets)
    bad=0; for s in "$@"; do verify_set "${s%/}" || bad=1; done; exit $bad;;
  push)
    if [ "${1:-}" = --new ]; then
      a=$(assets); set --
      for s in $(sets); do
        if [ -n "$(files "$s")" ] && [ -z "$(set_assets "$s" "$a")" ]; then set -- "$@" "$s"; fi
      done
      [ $# -gt 0 ] || { say "nothing new to upload"; exit 0; }
    fi
    [ $# -gt 0 ] || die "push SET... or push --new"
    gh release view "$TAG" -R "$REPO" >/dev/null 2>&1 || { say "creating release '$TAG' on $REPO"
      gh release create "$TAG" -R "$REPO" --title "Large files" \
        --notes "One zip per folder, see gh-release-sync.sh: pull SET" >/dev/null; }
    for s in "$@"; do push_set "${s%/}"; done;;
  pull)
    [ $# -gt 0 ] || die "pull SET... or pull --all"
    if [ "$1" = --all ]; then
      a=$(assets); set --
      for s in $(sets); do
        if [ -n "$(set_assets "$s" "$a")" ] && ! matches "$s"; then set -- "$@" "$s"; fi
      done
      [ $# -gt 0 ] || { say "everything on the release is here already"; exit 0; }
    fi
    for s in "$@"; do pull_set "${s%/}"; done;;
  -h|--help|help) sed -n 2,19p "$0";;
  *) die "unknown command $cmd (see --help)";;
esac
