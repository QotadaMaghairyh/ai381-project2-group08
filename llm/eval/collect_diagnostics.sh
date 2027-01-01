#!/usr/bin/env bash
set -euo pipefail

LOG="$RUNNER_TEMP/agent-api.log"
OUT="$RUNNER_TEMP/agent-decisions.jsonl"

: > "$OUT"

if [[ ! -f "$LOG" ]]; then
    echo "::warning::Agent diagnostic log unavailable"
    exit 0
fi

sed -n 's/^.*agent_prediction \({.*}\)$/\1/p' "$LOG" |
jq -Rc '
    fromjson?
    | select(type == "object")
    | select(
        .mode == "hybrid"
        and (.trace_id | type == "string")
        and (.trace_id | test("^[0-9a-f]{32}\\z"))
        and (.route | IN("prediction","clarification","invalid"))
        and (.validation | IN("valid","validation_failed"))
        and (.proposal | IN("not_parsed","valid","invalid_proposal","unverified_arguments"))
        and (.decision | IN("not_requested","unavailable","authorized","clarify","rejected"))
        and (.execution | IN("not_attempted","succeeded","execution_failed"))
        and (.tool_attempts | IN(0,1))
        and (.tool_count | IN(0,1))
    )
    | {
        trace_id, mode, route, validation,
        proposal, decision, execution,
        tool_attempts, tool_count
    }
' > "$OUT"

COUNT=$(wc -l < "$OUT")
UNIQUE=$(jq -r '.trace_id' "$OUT" | sort -u | wc -l)

echo "Diagnostic events: $COUNT"
echo "Unique trace IDs: $UNIQUE"

if [[ "$COUNT" -ne 16 || "$UNIQUE" -ne 16 ]]; then
    echo "::warning::Incomplete diagnostic evidence"
fi
