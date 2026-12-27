#!/bin/bash
# Copies the chat page out of an installed llama.cpp into web/. Nothing is downloaded: this starts llama-server
# without a model for a moment and asks it for the page's files.
#   ./get_page.sh [LLAMA_SERVER]
set -euo pipefail
cd "$(dirname "$0")"
server=${1:-llama-server} port=9947 new=$(mktemp -d)
mkdir "$new/none" "$new/web"
"$server" --port $port --models-dir "$new/none" > "$new/log" 2>&1 & pid=$!
trap 'kill $pid 2>/dev/null; rm -rf "$new"' EXIT
for _ in {1..60}; do curl -s localhost:$port/health > /dev/null && break; sleep 0.25; done
get() { curl -sf --compressed --create-dirs -o "$new/web/$1" "localhost:$port/${2-$1}"; }
get index.html ""
get service-worker.js                            # its list names every other file
{ grep -oE 'path:`[^`]+`' "$new/web/service-worker.js" | cut -d'`' -f2
  grep -ohE '(href|src)="\./?[^"]+"' "$new/web/index.html" | sed -E 's/^[a-z]+="\.\/?//; s/"$//'
  printf '%s\n' sw.js _app/version.json build.json manifest.webmanifest favicon.ico favicon.svg; } | sort -u > "$new/list"
while read -r f; do get "$f" || echo "not there: $f"; done < "$new/list"
rm -rf web && mv "$new/web" web
echo "$(find web -type f | wc -l | tr -d ' ') files, $(du -sh web | cut -f1), from $("$server" --version 2>&1 | grep -m1 version)"
