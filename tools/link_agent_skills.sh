#!/bin/sh
# Link each skill in .agents/skills from every agent skill folder.
# Run after a skill install: installers can write absolute links or skip folders.
# Usage: tools/link_agent_skills.sh
set -eu

cd "$(git rev-parse --show-toplevel)"
# Git Bash: make native Windows symlinks, not copies. Other shells ignore it.
export MSYS=winsymlinks:nativestrict

for source in .agents/skills/*/; do
  name=$(basename "$source")
  for folder in .claude/skills .gemini/skills; do
    mkdir -p "$folder"
    link="$folder/$name"
    if [ -e "$link" ] && [ ! -L "$link" ]; then
      echo "skip: $link is not a link" >&2
      continue
    fi
    (cd "$folder" && ln -sfn "../../.agents/skills/$name" "$name")
  done
done

for link in .claude/skills/* .gemini/skills/*; do
  if [ -L "$link" ] && [ ! -e "$link" ]; then
    echo "dangling: $link" >&2
  fi
done
