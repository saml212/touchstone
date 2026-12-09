# How the human-time estimate is computed

**Short version.** The estimate is a rough guide, not a measurement. On 66 Terminal-Bench
4.1 tasks it is wrong by a factor of 1.7 for the typical task and by 2.4 or more for one
task in five. It beats "always say 4.3 hours" only slightly, and that edge is not
statistically firm. Print it as a range, and label it indicative.

## Reference set
Terminal-Bench 4.1.0, all 66 tasks. The label is each task's `expert_time_estimate_hours`,
which the task authors wrote themselves. Labels run from 0.75 h to 60 h (median 4 h,
geometric mean 4.3 h). Frontier run data used for the run-feature candidates, 5 trials per
task, public Harbor Hub jobs: Claude Opus 5.5 (Claude Code), Gemini 4 Neon (Antigravity CLI),
GPT-6.2 Astra (Codex), Claude Fable 5.2 (Claude Code). Older models were not used.

## Features
Measured from the task directory: lines and non-comment command lines in `solution/solve.sh`
and every code file it names (including files in directories it names), instruction word
count, number of test functions and of `assert`/`expect` statements in `tests/`, compose
services (1 if none), agent timeout. The agent timeout is 28800 s for every task, so it
carries no signal. From run data: pass rate, mean seconds on solved runs, mean seconds over
all runs. When no run solved a task, mean seconds over all runs is used instead (a lower
bound on the time needed, since those runs failed or stopped).

## Model
Ordinary least squares on log(hours), at most 3 features, log1p-transformed. Features are
chosen by forward selection with a BIC gain of at least 2, done inside every
leave-one-out fold, so the error below is out of sample. The frozen model uses two
features:

    log(hours) = -1.872 + 0.495 * log1p(solution command lines) + 0.162 * log1p(test asserts)

The band is the 80th-percentile leave-one-out error (x2.42 either way).

## Leave-one-out error (66 tasks)
| model | median x | 80th pct x | within x2 | Spearman |
|---|---|---|---|---|
| (a) geometric-mean baseline | 1.88 | 2.83 | 52% | n/a |
| (b) static features | 1.66 | 2.42 | 65% | 0.64 |
| (c) run features only (Opus; 4-model average gives the same) | 1.88 | 2.83 | 52% | n/a |
| (d) static + run | 1.66 | 2.42 | 65% | 0.64 |

The selection never kept a run feature. A fixed-feature check without selection did not
help either: run features alone give x1.77 median, and adding them to the static features
moves the median only between 1.59 and 1.67. Single-feature Spearman with the label is about
0.64 for solution size and 0.17 to 0.23 for run time and pass rate. The paired-bootstrap
95% interval for the improvement of (b) over (a) in median log error is about -0.06 to
+0.41, so it includes zero: the gain is suggestive, not proven. Solution size is what does
the work. The label is hours of expert effort, and agent wall-clock time tracks tool and
model speed instead.

## Known limits
- Labels are the authors' own guesses, not timed human attempts. The estimator predicts
  what authors would write, not what a human would take.
- The fit is on 66 tasks of one benchmark. Tasks outside that style may fall outside it.
- One task (takens-embedding-lean, 60 h, 17k lines of Lean) is a strong outlier. Without
  it the static model scores x1.57 against x1.96 for the baseline.
- Test counting is regex-based. Tasks whose `tests/test.sh` check with custom helpers
  instead of `assert` score 0 asserts, which pulls the estimate down.
- The extension list for solution files was widened once after the first pass missed Lean,
  Coq, Verilog and Sage solutions. The fit was not tuned beyond that.
- Run-time durations came from Hub trial durations, which may include setup and
  verification; local code reads agent seconds from `result.json`. This only matters if
  run features are added later.
- Run features did not help, so the frozen model ignores them and the estimate does not
  depend on which model's runs are available. That is a finding about this data, not a
  proof that run time is uninformative.

## Reproduce
The frozen coefficients in `touchstone/human_time.py` were fit on 2026-12-04 (see `FIT_DATE`)
from the 66 Terminal-Bench 4.1.0 task directories and their public Harbor Hub run directories
(5 trials per task across the four frontier models listed above), using the leave-one-out
forward-selection OLS procedure described in [Model](#model).

Verify the frozen model and feature extractors with:

    uv run --locked pytest -q tests/test_human_time.py

Use `estimate_hours(static_features(task_dir))` for a `(hours, low, high)` triple.
