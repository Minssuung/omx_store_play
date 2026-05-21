#!/usr/bin/env bash
# PostToolUse hook for Edit/Write
# 환경/배포/설정 카테고리 파일 변경 시 fact-checker 서브에이전트 호출을 Claude에게 강제 안내.
# 차단하지 않음 — additionalContext만 주입.

set -u

input="$(cat)"

file_path="$(printf '%s' "$input" | python3 -c '
import sys, json
try:
    d = json.load(sys.stdin)
    print(d.get("tool_input", {}).get("file_path", ""))
except Exception:
    pass
' 2>/dev/null)"

if [ -z "$file_path" ]; then
    exit 0
fi

case "$file_path" in
    */CLAUDE.md \
    | */.claude/settings.json | */.claude/settings.local.json \
    | */.claude/hooks/* | */.claude/agents/* \
    | */config/*.yaml | */config/*.yml \
    | */scripts/verify_* | */scripts/record_* | */scripts/*.sh \
    | */pyproject.toml | */requirements*.txt \
    | */.env | */.env.* \
    | */Dockerfile* | */docker-compose* | */deploy/* \
    | */lerobot-upstream/src/lerobot/robots/bi_omx_* \
    | */lerobot-upstream/src/lerobot/teleoperators/bi_omx_* )
        msg="[fact-check guard] '${file_path}' is in the env/deploy/config category. \
Per project rule (CLAUDE.md > 에이전트 작업 가드, memory: fact_checker_active_usage), \
invoke the fact-checker subagent to independently verify this change before reporting completion. \
If the change is trivial (typo/whitespace/comment-only) you may skip — but state \"fact-check skipped: reason\" in your reply."
        printf '%s\n' "{\"hookSpecificOutput\": {\"hookEventName\": \"PostToolUse\", \"additionalContext\": \"${msg}\"}}"
        ;;
esac

exit 0
