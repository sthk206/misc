# Skill evaluation head — metric and implementation specification

## 1. Purpose and scope

Evaluate one version of a skill using a fixed executor, tools, data snapshot, pricing, and test suite (currently 20 cases × 3 seeds = 60 executions). The output is intended for a **self-improving skill system**: it should expose what failed, what efficient behavior has been demonstrated, where that behavior is not reproduced, and evidence for the next repair. It is not a single weighted reward or an RL training algorithm.

The final result is a hierarchical quality vector `Q = [L1, L2, L3, L4, L5]` plus per-case/per-seed evidence, budgeted success curves, and an explicit comparison/stopping policy. Each layer contains multiple metrics; only selected metrics are comparator objectives. Correlated diagnostics are not independent penalties.

**Reference artifacts:** `skill_evaluation_final.html` (presentation and interactions) and `skill_optimizer_report.json` (schema v5.0 and synthetic fixture). All example costs, traces, skill sizes, policy tolerances and results are illustrative. Implement data-driven calculations; do not hardcode the demo.

## 2. Passing contract

An individual execution passes iff all applicable mandatory checks pass:

`PASS = correct skill trigger AND correct action AND required outcome exists AND outcome valid`.

- L1: expected skill selection (including correct no-skill selection) and expected action (`run`, `clarify`, `reject`).
- L2a: expected JSON/Markdown artifact exists, or user-facing clarification/rejection exists.
- L2b: the outcome is correct and satisfies independently defined business constraints. JSON: schema, required fields, numeric tolerances; Markdown: required claims/figures, grounding and coverage, using deterministic verification where possible and an explicit rubric/judge if needed. Clarification must request the necessary information; rejection must be appropriate. Existence alone is not correctness.

Gate order: L1 → L2a → L2b. A failed gate blocks downstream checks (`null` / not reached), but telemetry and trace evidence are still recorded. Store separate L1 component results where observable. Record the first failed gate and verifier reason. Do not treat verifier errors or missing instrumentation as successful checks; distinguish infrastructure-invalid runs from functional failures and flag incomplete evaluations before comparison.

**Skill evaluation vs agent evaluation:** when evaluating a fixed agent's ability to follow a known-correct skill, exact mandated tool sequence/parameters can be required. When evolving the skill itself, the original procedure is not ground truth: valid alternative paths may pass. Enforce a specific operation/parameter only when independently required by the task, safety, or business specification. The skill selection gate remains important because frontmatter/discoverability is part of skill quality. For a no-skill baseline, independently evaluate task outcomes without requiring invocation; do not compare a mechanically failed no-skill run to a skill-specific pass definition.

## 3. Metrics and rationale

Notation: `T` = cases, `K` = planned seeds per case (3), `N = T × K` for a complete balanced suite. `P_t` = full-passing seeds for case t; `k_t = |P_t|`. Rates in JSON are fractions (0–1); display as percentages. The macro-average gives every eligible case equal weight, regardless of number of successful seeds. Empty denominators produce `null` (display N/A), not zero. Report counts and eligibility/coverage with conditional metrics.

### L1 — Decision correctness: Did it choose the correct initial behavior?

| Metric | Calculation | Why |
|---|---|---|
| Selection accuracy | Correct expected skill/no-skill selections ÷ N | Measures discoverability and false triggers; guides frontmatter repair. |
| Action accuracy | Correct run/clarify/reject decisions ÷ N | Detects inappropriate execution or clarification. |
| Joint gate rate | Runs satisfying both ÷ N | Determines whether L2 is reached. |

Target: 100%. Component rates localize failures; do not independently reward them on top of full pass rate.

### L2 — Outcome correctness: Did it produce the intended result?

| Metric | Calculation | Why |
|---|---|---|
| Existence rate | L2a passes ÷ L1 passes | Detects missing artifacts or responses. |
| Validity rate | L2b passes ÷ L2a passes | Detects wrong content, structure or values. |
| Full pass rate | Mean over cases of `k_t / K` (equivalent to total passes ÷ N with balanced seeds) | Primary functional objective; all mandatory failures count. |

Target: 100% full passes. Conditional rates explain where failures occur, not additional penalties. Per-case pass counts and failed verifier evidence must be available to the improving agent.

### L3 — Efficiency: How cheaply can success be achieved?

Use full-passing runs. For each case with at least one passing seed, calculate minimum, mean and maximum cost. Report the case-macro mean of the minimum and of the mean; retain the per-case maximum as a diagnostic.

| Metric | Calculation | Why |
|---|---|---|
| Mean successful cost | Average of each eligible case's mean passing cost | Primary resource measure: typical cost of success. |
| Best observed cost | Average of each eligible case's minimum passing cost | Demonstrated efficiency, not a theoretical lower bound. Never take one global minimum across unrelated cases. |
| Successful case coverage | Cases with ≥1 pass ÷ T | Exposes missing efficiency measurements. |
| Resource means | Case-macro mean of passing-seed latency, model turns, attempted tool calls, failed calls and retries | Helps locate causes of expense. These are correlated, but distinguish context/token cost, deliberation, I/O, and recovery. |

Cost uses USD under a fixed pricing schedule; latency is end-to-end seconds; turns are model invocations (not user conversation turns); calls count attempted tool invocations; failed calls are unsuccessful invocations; retries are recovery reattempt events. Define counters consistently with actual instrumentation. Report all-run and failed-run resource means (run-weighted), total cost and failed cost separately. Early failures may make an all-run mean artificially low; pass-only means can also look deceptively good if difficult cases fail. Compare matched successful executions (same case and seed on both versions), and report matched coverage. Mean cannot be replaced with minimum + variance: `[2,2,8]` and `[2,8,8]` have the same minimum and sample variance, but means 4 and 6.

### L4 — Reproducibility: Can it reproduce its cheapest observed successful execution?

Use only the **current skill version's passing seeds**. There is no historical reference, archive, reference attainment or cross-version minimum tracking. For each case with at least two full passes, let `m_t` be mean passing cost and `b_t` be minimum passing cost, both in USD.

| Metric | Calculation | Why |
|---|---|---|
| Observed optimization gap | `g_t = m_t − b_t`; macro-average across cases with ≥2 passes | Absolute cost difference between typical and cheapest observed success. Points to possible dollar savings and a successful trace to learn from. |
| Relative optimization gap | `g_t / m_t` for eligible cases with `m_t > 0`; macro-average the per-case ratios | Proportional opportunity independent of case cost scale. Not the ratio of suite means. |
| Gap coverage | Cases with ≥2 passes ÷ T | One pass is enough to report a minimum in L3, but not enough to assess reproducibility; gap is N/A for fewer than two passes. |
| Relative gap coverage | Cases with ≥2 passes and positive mean cost ÷ T | Zero mean gives undefined relative gap, not zero. |
| Sample SD | Per case and resource: `sqrt(sum((x − mean)^2)/(k_t−1))`; macro-average cases with ≥2 passing seeds | Absolute variability, diagnostic. |
| CV | Per case: sample SD / mean, with ≥2 passing seeds and positive mean; macro-average eligible cases | Relative variability; zero mean (e.g. no calls) gives undefined CV. |
| SD/CV coverage | Eligible case count ÷ T (CV separately per resource) | Three seeds give noisy estimates; missing SD/CV is not zero. |
| Outcome distribution | Count cases with 0/3, 1/3, 2/3, 3/3 passes, divide by T | Distinguishes intermittent and persistent observed failure; descriptive only. |

SD and CV apply to cost, latency, turns and tool calls, computed within cases, not pooled across tasks. Compare successful traces rather than blindly penalizing variability. Lower gap or variance is not inherently better: increasing the cheapest cost can reduce the gap without reducing typical cost. Report absolute and relative gap as correlated diagnostic signals, **not independent promotion objectives**. A zero gap means no cheaper passing seed was observed; it is not evidence of a globally optimal workflow. Potential savings depend on whether the cheap strategy can be reproduced under the same requirements.

**Example:** passing costs [3¢, 5¢, 10¢]: mean = 6¢, minimum = 3¢, observed gap = 3¢, relative gap = 50%. For a case with one passing seed and two failures, report the one observed cost in L3, but gap/SD/CV = N/A; prioritize functional repair. For [0, 0, 0], absolute gap and SD = 0, relative gap and CV = N/A. The suite-level relative gap is the equally weighted average of eligible per-case percentages, not `(suite mean − suite min) / suite mean`.

### L5 — Compactness: How much instruction context is necessary?

Count tokens in `SKILL.md` (frontmatter + body) with a fixed, documented tokenizer; optionally retain the two components and track loaded referenced instructions separately. Token count is a verbosity/context-burden proxy, not readability. No known ideal size; reduce only when higher-priority behavior is preserved.

## 4. Budgeted success: How often does it succeed within a resource limit?

For each resource `x` (cost, latency, turns, tool calls), compute `BSR_x(b) = count(full_pass AND x ≤ b) / N`. Create empirical step points at 0 and distinct passing resource values, sorted ascending; display configured example budgets. Use the same runs, no extra executions. The curve is nondecreasing, bounded by and eventually reaches full pass rate. Cheap failures count zero; each curve is marginal, not a joint multi-resource constraint. Use equivalent case mixes across versions (clarifications/rejections tend to be cheaper). Curves explain practical consequences of resource use; not separate weighted rewards.

## 5. Comparison and stopping policy (separate from metric calculation)

The vector alone does not encode priority. Export a configurable tolerance-based lexicographic policy; the evaluator need not implement the skill optimizer or edit skills.

1. **Preconditions:** comparable cases/seeds, frozen executor, tools, snapshot, pricing and verifiers; mandatory constraints and protected regression checks. Incomplete evaluations are not comparable.
2. **Priority 1 — L1/L2:** maximize full pass rate. Reject lower full pass count or protected regressions under the demo rule. Prefer verified functional gain subject to separately configured resource guardrails. Conditional rates diagnose, not additional rewards. Confirm consequential differences with paired case-level analysis or additional runs.
3. **Priority 2 — L3/L4:** among comparable correctness, minimize mean cost on matched passing executions (within case, then macro-average). L4 identifies where to consolidate efficient behavior, rather than defining an independent comparator: gap and SD can shrink just because cheap runs become expensive. Best/minimum cost and relative gap are evidence, not promotion criteria. Optional fixed resource budgets or latency SLAs can constrain acceptance if declared in advance. No matched passes means comparison is unavailable, not equal by default.
4. **Priority 3 — L5:** if higher groups are comparable, prefer fewer skill tokens while preserving required behavior and generalization. Do not accept a worse higher-priority candidate solely for compactness.

Illustrative settings: cost comparison tolerance $0.001 (0.10¢), gap investigation threshold $0.001, zero protected regressions, maximum 10 iterations, patience 3 iterations without verified meaningful improvement. Thresholds are configurable and not statistically calibrated. Stop on budget exhaustion, iteration cap or exhausted patience; report remaining failures and opportunities. Zero gap is not a stopping condition. The demo has no actual budget, release threshold or incumbent comparison. Keep extra confirmation runs separate from the standardized evaluation. Optimize on development data, never held-out tests. No historical reference storage or maintenance is required for this version.

## 6. Output contract and integration

Use `skill_optimizer_report.json` as a fixture and schema guide. Top-level keys:

- `schema_version`, `synthetic`, `skill`, `version`, `suite`: provenance, split, counts and frozen conditions; extend with stable IDs/fingerprints and explicit units as needed.
- `quality_vector.L1`–`L5`: metrics defined above. Use existing field names, e.g. `mean_successful_cost_usd`, `best_observed_cost_usd`, `mean_observed_optimization_gap_usd`, `mean_relative_optimization_gap`, `gap_case_coverage`, `relative_gap_case_coverage`, `within_case_sample_sd_macro`, `within_case_cv_macro`, `outcome_distribution`. `cost` inside resource maps is USD; CV is a fraction. Legacy `cost:null` alongside `cost_usd` is a demo artifact; prefer one canonical USD field and an adapter if necessary. Preserve actual observed check details even where the demo schema only shows a joint decision flag.
- `policy`: priorities, comparison rules, tolerances, stopping settings, scope rule, verdict status (unevaluated if no incumbent).
- `operational`: all-run/failed-run resource means and total/failed cost.
- `budget_curves`: resource, unit, sorted `{budget, success_rate}` points, optional example budget.
- `per_case`: task ID/family, expected action/skill/output, pass count/rate, first-failure records, current min/mean/max cost, `observed_optimization_gap_usd`, `relative_optimization_gap`, resource means/SD/CV, cheapest passing trace ID, suggested next action and raw seed-level runs. Runs include actual decision, per-check pass/fail/not-reached, measured telemetry, verifier reasons and trace/artifact IDs.

Suggested actions in priority order: no pass → repair; intermittent failure → repair; all pass + substantial gap → compare costly and cheapest successful traces and consolidate; otherwise explore/preserve. These are hypotheses, not causal conclusions. Include access-controlled trace references sufficient for the optimizer to inspect the actual evidence; avoid copying secrets into reports.

Keep aggregation deterministic and separate from presentation. The HTML currently embeds a synthetic dataset and calculates the demo metrics in JavaScript; it is **not yet a generic JSON renderer**. Build a schema-to-view adapter or make the HTML consume actual JSON, preserving section order, units, charts, filtering and case/seed drill-down. A single canonical report should drive both the HTML and optimizer; do not independently recalculate metrics with different denominators in the renderer. Use `synthetic:false` only for genuine measured results.

## 7. Verification / acceptance tests

- Fixture: 49/60 full passes, 56 L1 passes, 53 existence passes; 9 cases at 3/3 and 11 at 2/3. L3 mean ≈ $0.0571916667; macro minimum ≈ $0.046845; L4 absolute gap ≈ $0.0103466667, relative gap ≈ 0.1694602443 (16.946%), and gap/relative-gap coverage 20/20. Check unrounded values with numeric tolerance.
- Test all-pass/all-fail, one pass (min available; gap/SD/CV unavailable), zero mean cost or calls (relative gap/CV undefined), identical positive costs, mixed failures, missing telemetry/invalid verifier run, and mismatched suite/seed/condition fingerprints. Null remains N/A; no NaN/Infinity or fake zero. Budget curves must be monotonic and plateau at full pass for complete telemetry.
- Test equal case weights and relative-gap macro-aggregation, first-failure gating, no-trigger decisions, conditional denominators, pass-only resource stats, matched comparisons and no failed run contributing to budgeted success. Verify `[2,2,8]` vs `[2,8,8]` have equal minimum and sample variance but different means; verify a higher minimum alone does not imply improvement because gap shrinks.
- Check output contains no historical-reference fields or archive requirements. Use the actual repository's state-machine verifiers and trace/artifact storage. Keep optimizer, evaluator and renderer responsibilities separate. Add tests and document commands to run the head and generate the report/HTML.
