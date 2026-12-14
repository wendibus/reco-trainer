#!/usr/bin/env bash
# One ZIP for testers on Windows, macOS and Linux, with a short guide. Only files git knows are
# packed, so local files can never get in.
#   scripts/package-tester.sh <output-dir>
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "${1:?output folder missing}"
OUTPUT_DIR="$(cd "$1" && pwd)"
VERSION="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$PROJECT_DIR/package.json")"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT
NAME="Reco Trainer Test $VERSION"
TARGET="$STAGE_DIR/$NAME"
ZIP_PATH="$OUTPUT_DIR/Reco.Trainer.Test.$VERSION.zip"

cd "$PROJECT_DIR"
missing="$(git ls-files --others --exclude-standard -- '*.py')"
[ -z "$missing" ] || { echo "Not known to git, would be missing: $missing" >&2; exit 1; }
npx tsc --noEmit
npx vite build --outDir "$TARGET/ui" --emptyOutDir

git ls-files -z -- '*.py' model_registry.json frame_extractor.swift MODEL-EXCHANGE.md ':!tests' ':!scripts' ':!docker' \
  | rsync -a --from0 --files-from=- ./ "$TARGET/"
sed $'s/$/\r/' "Start Reco Preview Windows.bat" > "$TARGET/Start Windows.bat"
cp "Start Reco Preview.command" "$TARGET/Start Mac.command"
cp start-preview-linux.sh "$TARGET/Start Linux.sh"
chmod +x "$TARGET/Start Mac.command" "$TARGET/Start Linux.sh"
for guide in scripts/tester/*.txt; do  # Windows line ends, so every editor shows them well
  sed -e "s/@VERSION@/$VERSION/" -e $'s/$/\r/' "$guide" > "$TARGET/$(basename "$guide")"
done
printf '{"version": "%s"}\n' "$VERSION" > "$TARGET/version.json"
xattr -cr "$TARGET" 2>/dev/null || true
rm -f "$ZIP_PATH"
(cd "$STAGE_DIR" && zip -q -r -X "$ZIP_PATH" "$NAME")
echo "$ZIP_PATH"
