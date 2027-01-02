# Student 1 final investigation

**Coursework review only.** Keep Original A at `b70da0a7b68f542c4cacfaa8fcc9dbc3b0010c58`. Reject B, C, D and E. Production approval remains withheld. GS011 stability remains unresolved. See [Mohammad’s integration checklist](student1-integration-handover.md).

## Delivered scope

Student 1 delivered the bilingual [agent and RAG service](student1-agent-rag.md), the chat and readiness endpoints, strict single-customer validation, the Part 1 prediction client, and agent metrics and tests. Hybrid prediction requires a valid LLM action and matching arguments. Clarification stops execution. Knowledge answers use extractive retrieval over six approved sources with grounding checks and abstention. The [runbook](student1-runbook.md) covers operation.

## What the evidence establishes

- The approved historical [30/30 baseline](evidence/student1/candidate.json) evaluated `3afc74a`. The [independent warm-service gate](evidence/student1/regression-gate/README.md) passed 30/30 at `7437435`. The earlier [28/30 report](evidence/student1/original.json) includes a GS011 failure. These historical results do not qualify a later integration revision.
- At the same evaluated SHA `46a140d`, [CI attempt 1](https://github.com/QotadaMaghairyh/ai381-project2-group08/actions/runs/53169391712/attempts/1) failed only GS011, then [attempt 2](https://github.com/QotadaMaghairyh/ai381-project2-group08/actions/runs/53169391712/attempts/2) passed. Neither report recorded the model decision.
- [PR #14](https://github.com/QotadaMaghairyh/ai381-project2-group08/pull/14) added bounded decision metrics and opt-in sanitized prediction events without changing authorization. [PR checks](https://github.com/QotadaMaghairyh/ai381-project2-group08/actions/runs/53182713298) cover the observability revision.
- In [diagnostic CI run 53185331205](https://github.com/QotadaMaghairyh/ai381-project2-group08/actions/runs/53185331205), GS011 was the sole failure. The ordered 16 prediction events matched GS007–GS022 and their validation groups. The fifth event had valid fields and a valid `clarify` proposal, zero prediction attempts and zero returned calls. This confirms a clarification veto for that run by sequence alignment. Events have no case IDs. The model’s reason and causes of earlier failures remain unknown.

## Rejected experiments

Each row compares matched controls within one phase. The suites differ. Counts in parentheses are unintended prediction executions.

| Phase | Comparator | Candidate | Reason for rejection |
| --- | --- | --- | --- |
| 1.19 | A 56/56 (0) | B 52/56 (4) | Prompt change executed English ambiguity four times despite a separate 30/30 golden pass. |
| 1.20 | A 88/96 (8) | C 84/96 (12) | Revised prompt regressed both established ambiguity controls and missed English uncertainty. |
| 1.21 | A 128/160 (32) | D 156/160 (4) | Independent veto missed English deferral pending confirmation on every start. |
| 1.22 | D 25/44 (17) | E 40/44 (2) | Conditional veto missed a declarative English approval prerequisite twice. |

Original A executed requests despite English uncertainty and explicit Arabic withdrawal. Wider controls also exposed cancellation, conflict and delay errors. Correct ML results cannot establish user permission.

E passed 80/80 established trials and 36/40 new holdouts, totaling 116/120. Both D and E routed the same clear English hypothetical to knowledge twice and returned `unsupported`. The input-question heuristic treated hypothetical wording as a request for required fields. These were routing misses, with zero incorrect clarifications. E’s 6/6 GS011 and 899 passing software tests did not satisfy independent acceptance. C, D and E were ineligible for a complete golden run.

## Evidence verification without inference

The [checksum index](evidence/student1/investigation.sha256) references external files under `/workspaces/ai381-student1-evidence`. Phase 1.15 preserves both CI attempts. Phase 1.19 preserves the diagnostic report and decisions as artifacts `18418769222.zip` and `18419108540.zip`, plus `attribution.json`. B and C use their respective `changes.patch` files. D and E use named candidate patches. The comparison files are `ab.jsonl`, `ac.jsonl`, `ad.jsonl` and `de.jsonl`. Group by arm and count passed rows. For the 1.22 paired subset use the shared IDs in its plan.

Five original manifests verified 464 entries. Phase 1.16 has five source and baseline hashes and a patch matching commit `56593ce`. Its other files are fingerprinted here for the first time. No standalone 1.17 or 1.18 archives were found, so their phase-specific integrity remains unverified. Git and CI references above establish the available history.

Run from the repository root with the external archives mounted.

```bash
set -eo pipefail
index="$PWD/docs/part2/evidence/student1/investigation.sha256"
archive=/workspaces/ai381-student1-evidence
(cd "$archive" && sha256sum -c "$index")
for phase in 15 19 20 21 22
do
  (cd "$archive/phase1.$phase" && sha256sum -c SHA256SUMS)
done
sha256sum -c "$archive/phase1.16/files.sha256"
git diff dca0489 56593ce | cmp - "$archive/phase1.16/local.patch"
(cd docs/part2/evidence/student1 && sha256sum -c SHA256SUMS)
(cd docs/part2/evidence/student1/regression-gate && sha256sum -c SHA256SUMS)
```
