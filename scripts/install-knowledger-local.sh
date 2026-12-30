#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_SRC="${REPO_ROOT}/bin/knowledger"
SKILL_SRC_ROOT="${REPO_ROOT}/skills/knowledger"
BIN_DIR="${HOME}/.local/bin"

SKILL_NAMES=(knowledger knowledger-shared knowledger-qa knowledger-brief knowledger-space)
TARGET_SKILL_DIRS=()
[[ -d "${HOME}/.codex/skills" ]] && TARGET_SKILL_DIRS+=("${HOME}/.codex/skills")
[[ -d "${HOME}/.agents/skills" ]] && TARGET_SKILL_DIRS+=("${HOME}/.agents/skills")

if [[ "${1:-}" == "--uninstall" ]]; then
  rm -f "${BIN_DIR}/knowledger"
  for base in "${TARGET_SKILL_DIRS[@]}"; do
    for name in "${SKILL_NAMES[@]}"; do
      rm -rf "${base}/${name}"
    done
  done
  echo "Uninstalled knowledger CLI symlink and Skill links."
  exit 0
fi

mkdir -p "${BIN_DIR}"
ln -sfn "${BIN_SRC}" "${BIN_DIR}/knowledger"
echo "Linked CLI: ${BIN_DIR}/knowledger -> ${BIN_SRC}"

if [[ "${#TARGET_SKILL_DIRS[@]}" -eq 0 ]]; then
  mkdir -p "${HOME}/.codex/skills"
  TARGET_SKILL_DIRS+=("${HOME}/.codex/skills")
fi

for base in "${TARGET_SKILL_DIRS[@]}"; do
  for name in "${SKILL_NAMES[@]}"; do
    ln -sfn "${SKILL_SRC_ROOT}/${name}" "${base}/${name}"
    echo "Linked Skill: ${base}/${name} -> ${SKILL_SRC_ROOT}/${name}"
  done
done

if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo ""
  echo "Note: add ${BIN_DIR} to your PATH (e.g. export PATH=\"\${HOME}/.local/bin:\${PATH}\" in ~/.zshrc)."
fi
echo ""
echo "Done. Restart/reload Codex (or open a new session) and invoke /knowledger or \$knowledger."
