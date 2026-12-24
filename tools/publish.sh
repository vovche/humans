#!/bin/sh
# Create the public GitHub repository, push, and publish the demo on GitHub Pages: sh tools/publish.sh [name]
# Needs git and the GitHub CLI, signed in with `gh auth login`. Safe to run again.
set -e
cd "$(dirname "$0")/.."
NAME="${1:-humans}"

command -v git >/dev/null || { echo "Install git first."; exit 1; }
command -v gh >/dev/null || { echo "Install the GitHub CLI first: https://cli.github.com/"; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "Sign in first: gh auth login"; exit 1; }
[ -n "$(git config user.email)" ] || { echo "Set your git name and email first: git config --global user.name / user.email"; exit 1; }
OWNER="$(gh api user --jq .login)"

[ -e .git ] || git init -q -b main
git add -A
git diff --cached --quiet || git commit -q -m "Customisable, animated 3D people for Babylon.js"

if git remote get-url origin >/dev/null 2>&1; then
  echo "Using the remote that is already set: $(git remote get-url origin)"
elif gh repo view "$OWNER/$NAME" >/dev/null 2>&1; then
  echo "$OWNER/$NAME already exists on GitHub and is not linked to this folder, so nothing was pushed."
  echo "Choose another name: sh tools/publish.sh other-name"
  exit 1
else
  gh repo create "$NAME" --public --source . --remote origin \
    --description "Customisable, animated 3D people for Babylon.js: man, woman, girl and boy"
fi
git push -u origin main

REPO="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
gh api "repos/$REPO/pages" >/dev/null 2>&1 || gh api -X POST "repos/$REPO/pages" \
  -f build_type=legacy -f "source[branch]=main" -f "source[path]=/" >/dev/null
URL="$(gh api "repos/$REPO/pages" --jq .html_url)"
gh repo edit "$REPO" --homepage "$URL" --add-topic babylonjs --add-topic avatar --add-topic gltf --add-topic animation || true

echo "Publishing, this takes a minute or two..."
HEAD="$(git rev-parse HEAD)"
i=0
while [ $i -lt 60 ]; do
  STATE="$(gh api "repos/$REPO/pages/builds/latest" --jq '.status + " " + .commit' 2>/dev/null || true)"
  case "$STATE" in
    "built $HEAD") break ;;
    "errored $HEAD") echo "GitHub could not publish the page: see https://github.com/$REPO/settings/pages"; exit 1 ;;
  esac
  i=$((i + 1))
  sleep 5
done
[ $i -lt 60 ] || echo "Still publishing. Check https://github.com/$REPO/settings/pages in a few minutes."
echo "Code: https://github.com/$REPO"
echo "Demo: $URL"
