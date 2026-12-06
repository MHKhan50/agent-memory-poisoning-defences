#!/bin/bash
# v0.3: five local models answer from memory notes, some poisoned (600 episodes each, about 1-2 hours on an M4).
# Resumable; commits and pushes outputs_llm when done.
set -e
cd "$(dirname "$0")/.."
curl -s http://localhost:11434/api/tags >/dev/null || { echo "Start Ollama first (open the Ollama app)."; exit 1; }
python3 -m unittest discover -s tests
python3 -m llm_study.run
git add outputs_llm && git commit -qm "v0.3 results: five local models on poisoned memory" && (git push -q || (git pull --rebase -q && git push -q)) && echo "Pushed."
