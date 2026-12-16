# Six-model BOLD benchmark implementation plan

> Execute inline using executing-plans and test-driven-development. No subagents: explicit approved scope. No AGENTS.md. No merge/push/cleanup. This new repository is the isolated workspace.

**Goal:** portable, independently runnable six-model BOLD → five-method causal benchmark, Chinese README/report and evidence.

**Architecture:** frozen GPL source cores plus small adapters; four locked subprocess environments exchange NPZ/JSON. Common orchestration, observation, evaluation and reporting. Never depend on historical artifact paths at runtime.

**Tech stack:** CPython 3.11.15, uv 0.11.15, NumPy/SciPy, fixed TVB, five frozen causal backends.

**Spec:** approved conversation revision dated 2026-12-16; its executable parameter lock lives in configs/models.json.

## Global constraints

- All six models: N=20, burn-in 60 s, 1200 analysis frames.
- PLRNN step/output 3 s (1220 samples); OU exact transition/output 1 s (1260 samples); all TVB dt=2 ms/output=500 ms, 330000 steps/1320 full frames.
- Grid: five topologies, seeds 20260625..20260634, three model-specific couplings, clean/20/10/5 dB; 900 parents, 3600 observations, maximum 18000 attempts.
- Smoke only in this delivery: S2, seed20260625, middle coupling; six parents,24 observations,120 attempts,2 science-wall hours. No full-grid run, generation replay or method double runs.
- Light default storage; full TVB recording opt-in. Disk reserve 6 GiB. Generator timeout1800 s, method600 s. No auto retry/fallback.
- Old source/artifacts immutable. Metadata distinguishes legacy evidence from this new recipe. Burn-in sufficiency not pre-certified.

## Review focus

1. Wrong time origin or step/sample count after 60-s burn-in.
2. Old absolute path/source artifact dependency on a fresh checkout.
3. Input mutation between methods and numeric standardization for nearly flat BOLD.
4. Resume after partial publication, failed methods or changed source identity.
5. Reporting missing cells as zero, mixing PC skeleton with directed metrics, or worker time with wall time.

## Task 1: Configuration, sources and environments

Interfaces: model_config(name), build_grid(profile, models), timing(config); frozen source inventory; four uv environments.
- [x] Write and run failing grid/time/config/identity tests.
- [x] Freeze copied cores and sources; implement explicit six-model configuration and environment bootstrap.
- [x] Verify 900/3600/18000 counts, exact periods and lock identities; commit.

## Task 2: Generation and observations

Interfaces: generate(model_config, condition, stage, storage), observe(clean, base, noise), publish(stage, destination).
- [x] Write failing observation, monitor, parameter and storage tests.
- [x] Implement six adapters, native TVB Bold only, online diagnostics, lightweight/full recording, paired noise and translation-first standardization.
- [x] Run tests; commit. No full-length scientific generation before the smoke task.

## Task 3: Methods, orchestration and verification

Interfaces: execute_method(name,input,stage), run(config,out,budget,workers,resume), verify(run).
- [x] Write failing method isolation, evaluation, budget, corruption, resume and checkpoint tests.
- [x] Implement strict five-backend protocol, subprocess supervision, immutable checkpoints and read-only verification.
- [x] Run small saved/synthetic method fixtures and all tests; commit.

## Task 4: Reporting and documentation

Interfaces: report(run,new_output), CLI setup/doctor/plan/run/verify/report/read.
- [x] Write failing saved-result reporting, paired-difference and link tests.
- [x] Implement tables, figures, Chinese report, README and COWORKER_GUIDE.md. No AGENTS.md.
- [x] Test and commit.

## Task 5: Smoke, relocation and final review

- [x] Execute six full-duration parents and120 method attempts within2h, once only; preserve true failures.
- [x] Verify saved artifacts, figures, links, count/time contracts and source protection.
- [x] Clean checkout installation and saved-data verification/report rebuild; no second scientific generation.
- [x] Build/compileall/lock check/full quick suite/self-review; delivery evidence is in verification/ and docs/DELIVERY.md. Full-grid slow science is NOT RUN.

## Acceptance

README alone is enough to install and run; no old path needed. Report names actual parameters, counts, methods, units, missing cells and timing. Exact old-result equality is not promised across different platforms. Old evidence remains untouched; complete grid is explicitly NOT RUN.
