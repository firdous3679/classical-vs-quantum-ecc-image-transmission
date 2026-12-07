#!/usr/bin/env bash
# Build the public snapshot of this repository: the tree of one named commit, without private or dataset-derived
# files, in a new folder next to this one, with a fresh git repository holding a single commit (no history).
# DECISIONS.md D91. This script is itself private: it is not copied into the snapshot.
#
#   bash scripts/make_public_snapshot.sh <commit> [destination]
#   default destination: ../classical-vs-quantum-ecc-image-transmission (must not exist yet)
#
# Author of the snapshot commit: SNAPSHOT_AUTHOR_NAME (default "Firdous Kausar") and SNAPSHOT_AUTHOR_EMAIL.
# The e-mail defaults to a placeholder until the author gives the address to use; the machine-hostname address
# of this repository's commits is never used.
set -euo pipefail

SRC=$(cd "$(dirname "$0")/.." && pwd)
COMMIT=${1:?usage: bash scripts/make_public_snapshot.sh <commit> [destination]}
DEST=${2:-$SRC/../classical-vs-quantum-ecc-image-transmission}
NAME=${SNAPSHOT_AUTHOR_NAME:-Firdous Kausar}
EMAIL=${SNAPSHOT_AUTHOR_EMAIL:-author-email-placeholder@example.invalid}

FULL=$(git -C "$SRC" rev-parse --verify "$COMMIT^{commit}")
[ -e "$DEST" ] && { echo "error: $DEST already exists; remove it or give another destination" >&2; exit 1; }
case "$EMAIL" in *.local|*.lan|*byod*) echo "error: refusing a machine-hostname e-mail: $EMAIL" >&2; exit 1 ;; esac

# ---------------------------------------------------------------- what is left out
FIXED_EXCLUDES=(
  "QLDPC Project Context and Handoff.md"            # internal handoff notes
  "IMPLEMENTATION_LOG.md"                           # detailed log (kept in the private record)
  "scripts/make_public_snapshot.sh"                 # this private tool
  ".Rhistory"
  # the 11 figures that show dataset images
  "figures/phase2_concealment.png"
  "figures/phase3_importance.png"
  "results/brisc3_context/erase_examples.png"
  "results/brisc_shortcut/cropped_examples.png"
  "results/brisc_shortcut/padded_examples.png"
  "results/importance/brisc3_example_glioma.png"
  "results/importance/brisc3_example_meningioma.png"
  "results/importance/brisc3_example_pituitary.png"
  "results/importance/pneumoniamnist_example.png"
  "results/rsna/erase_examples_128.png"
  "results/rsna/size_examples.png"
)
# directories and patterns (matched against the commit's file list)
PATTERN_EXCLUDES='^(Research Papers/|results/runs/[^/]*_smoke/|results/runs/[^/]*/test_predictions\.csv$)'

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git -C "$SRC" ls-tree -r -z --name-only "$FULL" | tr '\0' '\n' > "$TMP/all.txt"

: > "$TMP/excluded.txt"
for f in "${FIXED_EXCLUDES[@]}"; do grep -Fxq -- "$f" "$TMP/all.txt" && echo "$f" >> "$TMP/excluded.txt"; done
grep -E "$PATTERN_EXCLUDES" "$TMP/all.txt" >> "$TMP/excluded.txt" || true

# tracked files that match the commit's own .gitignore
mkdir -p "$TMP/probe"
git -C "$SRC" show "$FULL:.gitignore" > "$TMP/probe/.gitignore"
git -C "$TMP/probe" init -q
(cd "$TMP/probe" && tr '\n' '\0' < "$TMP/all.txt" | git check-ignore --no-index -z --stdin 2>/dev/null | tr '\0' '\n') \
  >> "$TMP/excluded.txt" || true
sort -u "$TMP/excluded.txt" -o "$TMP/excluded.txt"

# ---------------------------------------------------------------- export, prune, commit
mkdir -p "$DEST"
git -C "$SRC" archive --format=tar "$FULL" | tar -x -C "$DEST"
while IFS= read -r f; do [ -n "$f" ] && rm -f -- "$DEST/$f"; done < "$TMP/excluded.txt"
find "$DEST" -depth -type d -empty -delete
mkdir -p "$DEST"

git -C "$DEST" init -q -b main
git -C "$DEST" config user.name "$NAME"
git -C "$DEST" config user.email "$EMAIL"
git -C "$DEST" add -A
GIT_AUTHOR_NAME="$NAME" GIT_AUTHOR_EMAIL="$EMAIL" GIT_COMMITTER_NAME="$NAME" GIT_COMMITTER_EMAIL="$EMAIL" \
  git -C "$DEST" commit -q -m "Public snapshot: code, plans and small results for the paper

Classical and quantum error correction for image transmission over quantum channels: a comparison at equal qubit cost.
Snapshot of the final tree; the full development history is kept privately and is available to editors and reviewers on request."

# ---------------------------------------------------------------- report and verify
echo "Snapshot of $FULL -> $DEST"
echo "Left out ($(wc -l < "$TMP/excluded.txt" | tr -d ' ') files):"
sed 's/^/  /' "$TMP/excluded.txt"

git -C "$DEST" ls-files > "$TMP/snap.txt"
bad=0
while IFS= read -r f; do
  if [ -e "$DEST/$f" ] || grep -Fxq -- "$f" "$TMP/snap.txt"; then echo "error: excluded file present: $f" >&2; bad=1; fi
done < "$TMP/excluded.txt"
if grep -E "$PATTERN_EXCLUDES" "$TMP/snap.txt"; then echo "error: excluded pattern present (above)" >&2; bad=1; fi
for f in "${FIXED_EXCLUDES[@]}"; do
  if [ -e "$DEST/$f" ]; then echo "error: excluded file present: $f" >&2; bad=1; fi
done
[ "$(git -C "$DEST" rev-list --count HEAD)" = "1" ] || { echo "error: snapshot does not have exactly one commit" >&2; bad=1; }
[ "$bad" = 0 ] || exit 1
echo "Check passed: none of the left-out files is in the snapshot; 1 commit; author $NAME <$EMAIL>."
[ "$EMAIL" = "author-email-placeholder@example.invalid" ] && echo "Note: the author e-mail is a placeholder (set SNAPSHOT_AUTHOR_EMAIL)."
exit 0
