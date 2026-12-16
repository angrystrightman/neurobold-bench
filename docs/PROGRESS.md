# Implementation progress

2026-12-16: approved revision frozen. New independent repository on feat/unified-bold-bench; sources read-only.

## Completed implementation

- Configuration, all six adapters, four locked environments, five method wrappers, immutable checkpoints and saved-data reporting implemented.
- One smoke run at producer commit `29babdb07b7d5402f659c519aaa147360223e9aa`: 6 completed parents, 24 completed observations, 120 completed method attempts; 582.1391503512859 seconds controller science wall.
- Five additional direction fixture fits: all pass, 9.369237899780273 seconds. These are not extra scientific seeds or smoke attempts.
- Saved-array/hash/metric verification passes without generation or fitting. 120 metric rows and 90 paired noise differences checked against original result files.
- 25 quick tests pass, including fake-controller resume and artificial full-HDF5 storage inputs; these tests do not produce another scientific trajectory.
- Report figures follow the Scientific Visuals & Tables specification: per-topology paired curves, PC separate, model-unit traces with independent scales and no invented intervals.

## Final delivery checks

Clean-checkout environment installation and relocated saved-data verification/reporting passed at checkout `eea0196282e6850cab7585e056207ed2faa76794`. All659 smoke artifact files match byte-for-byte; five rebuilt CSV tables match exactly. New virtual environments reuse only the public package download cache, not historical scientific environments. The25 quick tests also pass from that checkout. Full grid: NOT RUN.

## Post-smoke non-scientific fixes

- Recheck finalized state after acquiring the run lock, closing a resume race. Regression test failed before the patch and passed afterward.
- Full-storage HDF5 chunks now accept an artificial sub-1000-step test case. Production steps remain330000; light smoke outputs are unaffected.
- Timing labels clarified: method wrapper includes imports, not pure fit CPU time. No scientific parameter, GT, score or saved run was changed.

## Decisions

- No subagents and no AGENTS.md, per approved plan. Final review will be an explicit self-review, not claimed independent.
- Retain the implementation ledger; user prohibited cleanup, overriding the skill's optional scratch deletion.
- Four environments remain isolated; no global install, no copied virtual environments.
- Full grid is configured but not authorized for execution in this delivery.
