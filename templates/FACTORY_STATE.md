# FACTORY_STATE

<!-- Shared state of one /train-factory run. Schema and write rules:
     .claude/skills/ml-factory/references/factory-state.md
     Keep these seven sections, in this order. Edit only the sections you own. -->

## Goal
<!-- owner: orchestrator. Written once when the run starts, never edited afterwards. -->
goal: (the user's request, verbatim)
acceptance:
- (metric key) (>=, >, <= or <) (number)
device: (gpu, or cpu only when the goal asks for CPU training)
project_root: (absolute path)
run_dir: (absolute path)
run_id: (id)

## Round
<!-- owner: orchestrator. -->
round: 1 of 3
refusals_this_round: 0 of 2

## Current spec
<!-- owner: spec agent. Replaced whole each round. -->
(none yet)

## Job manifest
<!-- owner: builder agent. Replaced whole each round. -->
(none yet)

## Reviewer verdict
<!-- owner: reviewer agent. Replaced whole each round. -->
(none yet)

## Metrics history
<!-- owner: orchestrator. Append only, one block per dispatch attempt. -->
(none yet)

## Next action
<!-- Exactly one line under this comment: SPEC, BUILD, DISPATCH, REVIEW, DONE, or BLOCKED: reason. -->
SPEC
