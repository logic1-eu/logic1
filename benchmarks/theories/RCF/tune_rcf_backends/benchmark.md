# RCF backend tuning progress

This directory holds pytest benchmarks for tuning the Sage backend and the
FLINT backend across Git branches. Record dated progress, decisions,
validation, and measurements here as the work continues.

Standing scope rule (2026-11-16): exclude all Redlog-related benchmarks,
including indirect Redlog calls, comparisons with Redlog, and Redlog-based
result checks. Apply this rule to every future addition. All current cases
comply.

## 2026-11-16 — Initial setup

Created `benchmarks/theories/RCF/tune_rcf_backends/` and `benchmark.py`.
The setup was made on branch `feature/native-dnf`, with HEAD at `42bc754`;
the new files are not part of that revision.

Initially, `benchmark.py` contained only its module docstring, providing:

- A human-readable table for benchmark names and timings in seconds.
- Summary rows for the sum, arithmetic mean, and median.
- Fields for the measurement date, backend, Git branch and revision,
  environment, and command options.
- Instructions for adding `test_*` functions using the `pytest-benchmark`
  fixture and saving results as JSON.

The user chose to maintain the docstring table and summary manually.
Each benchmark's timing will be its mean time per invocation from the
JSON result's `stats.mean`. The summary statistics will be computed across
these per-benchmark times before rounding for display. Their sum is not
the elapsed time of the pytest session.

Once the intended Git branch is selected, run benchmarks sequentially
from this directory:

```sh
export PYTHONPATH=../../../.. PYTHONHASHSEED=0
pytest benchmark.py --benchmark-only --benchmark-json=results.json
```

The explicit filename is required because `benchmark.py` does not match
pytest's default discovery patterns. Use the same cases and options when
comparing branches, and retain measurement provenance with the results.

### Validation

Checks used the `logic1_dev` Conda environment. Commands below were run
from the repository root:

```sh
conda run -n logic1_dev mypy --follow-imports=skip benchmarks/theories/RCF/tune_rcf_backends/benchmark.py
conda run -n logic1_dev pytest benchmarks/theories/RCF/tune_rcf_backends/benchmark.py --collect-only -q
```

- Mypy passed for the new module.
- Pytest collected zero tests and returned exit code 5, as expected for
  the empty benchmark module.
- Python syntax, the 80-column docstring limit, and trailing whitespace
  checks passed.
- No RCF backend was exercised by these checks.

### State after setup

No benchmark cases or measurements existed at this stage. The timing
and summary tables used `--` placeholders.

## 2026-11-16 — Motor cases and local input snapshot

Added all 13 examples from `motor_series/test_simplify_motor.py` to
`benchmark.py`. Each case calls `simplify(formula)` with no option overrides.
The current defaults include `implicit_ranges=True` and `substitute=2`.
The expected output sizes were copied from the existing table's `T/2`
column into `EXPECTED_OUTPUT_ATOMS`; both input and output atom counts
are asserted. No Redlog benchmarks or equivalence checks were added.

| Series | Input atoms | Expected output atoms |
| ---: | ---: | ---: |
| 1 | 710 | 491 |
| 2 | 1420 | 801 |
| 3 | 94 | 72 |
| 4 | 292 | 184 |
| 5 | 157 | 132 |
| 6 | 994 | 412 |
| 7 | 248 | 135 |
| 8 | 473 | 242 |
| 9 | 235 | 127 |
| 10 | 478 | 413 |
| 11 | 168 | 140 |
| 12 | 2176 | 1914 |
| 13 | 358 | 294 |

The timed operation uses `benchmark.pedantic` with `rounds=1`,
`iterations=1`, and `warmup_rounds=0`. Formula construction and both size
assertions are outside the timed call.

The user requested that benchmark data remain in this directory because
sibling files could change when switching branches. Accordingly:

- `motor_inputs.py` is a byte-for-byte copy of
  `benchmarks/theories/RCF/motor_series/motor_inputs.py` at revision
  `42bc75470fbd18d79b07e574e32ad5f265b7e60e` on `feature/native-dnf`.
  Its SHA-256 is
  `9d9e82213ccf0a0399e0f49bd51465b1f1f6238446a0513a5e1b343f28dd909f`.
- This snapshot retains all formula builders, polynomial expressions,
  intentional duplicates, input atom counts, and source provenance.
  Series 14 duplicates series 1 and remains omitted.
- `benchmark.py` now imports the local `motor_inputs` module. Expected
  output counts are stored directly in `benchmark.py`; no benchmark data
  are imported from sibling directories.
- Keep this directory's files together when carrying the benchmark suite
  between branches. `PYTHONPATH` selects the checkout's Logic1 implementation.

### Current state and next work

The suite and its input data are now self-contained in this directory.
The local snapshot matches its source exactly. Mypy passed for both Python
files. Static checks confirmed their syntax, all 13
expected result sizes against the original table, and the benchmark
module's line widths. No benchmarks were executed after the user's
instruction to defer them.

Wait until the intended branch has been selected and execution is
requested before running benchmarks. The docstring timing and summary
tables retain `--` placeholders.

## 2026-11-16 — Period-9 case with workers=0

Added `test_qe_period9` from `period9/test_qe_period9.py`, restricted to
`workers=0`. It asserts the known input count of 38 atoms and the expected
result `T`. All other QE settings use their defaults. The timing setup
uses one round, one iteration, and no warmup; formula construction and
assertions remain outside the timed call.

`period9_inputs.py` is a byte-for-byte local copy of
`benchmarks/theories/RCF/period9/period9_inputs.py` at revision
`42bc75470fbd18d79b07e574e32ad5f265b7e60e` on `feature/native-dnf`.
Its SHA-256 is
`9ee6818ddbc491187905af14977a6908f725a98ac8983f0525eb7ad49d248b87`.
The snapshot includes the full recurrence formula, quantification and
variable ordering, input atom count, and bibliographic provenance.
The benchmark imports this local copy, with no dependency on the sibling
period9 directory.

The suite now contains 14 cases: 13 motor simplification cases and one
period-9 QE case. The docstring includes an unmeasured period-9 row.
Benchmark execution remains deferred until the intended branch is selected
and a run is requested.

Validation in `logic1_dev` passed: mypy checked all three Python files,
and pytest `--collect-only` found exactly 14 cases with the Sage backend
selected. Static checks confirmed the exact input copy, Python syntax,
`workers=0`, timing settings, and the benchmark module's line widths.
No benchmark functions were executed, and no period-9 timings or result
checks were run. The FLINT backend was not checked.

## 2026-11-16 — MTP-2 cases for k=3 and k=4

Added the Logic1 `test_qe_mtp2` cases from `mtp/test_qe_mtp2.py` for
`k=3` and `k=4`. Their known output sizes, copied into `MTP2_CASES`,
are 36 and 160 atoms, respectively. Each case asserts that the result
is not `None` and has the expected number of atom occurrences.
The Redlog cases are excluded under the standing scope rule.

Both cases call `qe` with its default settings, including the current
default `workers=0`. Input construction occurs before the timed call.
Timing uses one round, one iteration, and no warmup; result assertions
remain outside timing.

`mtp2_inputs.py` is a byte-for-byte local copy of
`benchmarks/theories/RCF/mtp/mtp2_inputs.py` at revision
`42bc75470fbd18d79b07e574e32ad5f265b7e60e` on `feature/native-dnf`.
Its SHA-256 is
`c24cf62df7b14254a746d21adede20d1a6e3a040a1f397fbb81124b44a3123d8`.
The snapshot retains the formula builder, variable ordering, helper for
interactive variable assignment, and bibliographic provenance. The
benchmark imports this local copy and stores the expected result sizes
locally, with no runtime dependency on the sibling MTP directory.

The suite now contains 16 cases. Both new timing rows remain `--`;
benchmark execution remains deferred until the intended branch is selected
and a run is requested.

Validation in `logic1_dev` passed: mypy checked all four Python files,
and pytest `--collect-only` found exactly 16 cases with the Sage backend
selected, including only `k=3` and `k=4` for MTP-2. Static checks confirmed
the exact input copy, Python syntax, and expected result sizes against
the original Logic1 table. No benchmark functions or result assertions
were executed. The FLINT backend was not checked.

## 2026-11-16 — Separate Sage and FLINT tables

Duplicated the docstring's timing and summary tables into separate Sage
backend and FLINT backend sections. Each section lists the same 16
benchmarks and has its own measurement metadata and sum, mean, and median.
Compute these statistics independently from each backend's measurements.

All timings and summary values remain `--`. This was a documentation-only
change; no benchmarks were executed.

## 2026-11-16 — MTP-3 case for k=2

Added `test_qe_mtp3[k=2]` with default QE settings, including the current
default `workers=0`. The input has 20 atom occurrences: 12 marginal-sum
equations and eight non-negativity constraints. The case asserts this
input size, a non-`None` result, and that no quantified variables remain.

The existing `mtp/test_qe_mtp3.py` benchmarks `k=3`; its output-size bounds
of 80,000 to 100,000 atoms are specific to that input. At this stage, no
saved result size for `k=2` was found, so an output-size assertion was
deferred. No QE computation was performed when adding the case.

Copied the input builder and its helper into local `mtp3_inputs.py` from
`benchmarks/theories/RCF/mtp/mtp3_inputs.py` at revision
`42bc75470fbd18d79b07e574e32ad5f265b7e60e` on `feature/native-dnf`.
Both functions are unchanged. The local copy omits the source's eager
`k=3` input construction and its associated count and output-size bounds;
its module docstring now describes construction before the timed call.
Bibliographic provenance is retained. The local file's SHA-256 is
`76d9a48cbdf04a2597fa2899844fd20619eec398ddbe098983b2b2a7abbe9659`.

The benchmark builds `mtp3(k=2)` before timing and uses one round, one
iteration, and no warmup. Assertions are outside timing. All inputs and
case settings are local to this directory, and Redlog remains excluded.
Both backend tables now have 17 rows, with all timing values still `--`.

Validation in `logic1_dev` passed: mypy checked all five Python files,
and pytest `--collect-only` found exactly 17 cases with the Sage backend
selected. Static checks confirmed unchanged input-builder functions,
the single `k=2` case, matching backend tables, syntax, and line widths.
No benchmark functions or result assertions were executed. The FLINT
backend was not checked.

## 2026-11-16 — Exact MTP-3 output size and table formatting

At the user's request, computed MTP-3 with `k=2` exactly once to determine
its output size. The direct `qe` call used default settings, including
`workers=0`, after importing `benchmark.py` to initialize the same inputs
as the suite. The imported Logic1 package was verified to belong to this
checkout. The result had **48 atom occurrences** and no quantified
variables; the input had 20 atom occurrences.

This check used the Sage backend (Sage 10.9), CPython 3.14.10, and the
`logic1_dev` environment on `feature/native-dnf` at revision
`42bc75470fbd18d79b07e574e32ad5f265b7e60e`, with the benchmark files still
untracked. The FLINT backend has not been checked for this result size.
Stored 48 as the expected output size in `MTP3_CASES` and added the
corresponding assertion to `test_qe_mtp3`.

This was a result-size computation, with no timing measurement or
execution of the other benchmark cases. Both backend timing tables and
their summaries retain `--` placeholders.

The formatting check found that all 13 motor rows were one space wider
than the header and borders in each backend's timing table. Corrected
their padding while preserving the row names and placeholder values.

Verification passed: all four grid tables parse correctly with Docutils,
their borders and cells align, and both backend sections contain the same
17 cases. Mypy passed, and pytest `--collect-only` found all 17 cases with
the new expected-output parameter. QE was not executed again.

## 2026-11-16 — Remove the slowest motor case

Removed `test_simplify_motor[series12]` from the selected benchmark cases,
the expected-output mapping, and both backend timing tables. The earlier
single-call Sage run on `feature/native-dnf` identified it as the slowest
motor case at 1.623449500 seconds. This selection reused the original
temporary results; no benchmark was rerun and no timing baseline was
populated.

The local input snapshot remains intact for provenance, while case
selection explicitly excludes `series12`. The suite now contains 16
cases: 12 motor simplification cases, period-9, two MTP-2 cases, and one
MTP-3 case. Both backend tables contain the same 16 cases.

Mypy and static table-format checks passed. Pytest `--collect-only` found
exactly 16 cases with the Sage backend selected, with `series12` absent.
No benchmark functions were executed; the FLINT backend was not checked.

## 2026-11-16 — Source QE examples

Added the cases from `logic1/theories/RCF/test_qe.py`, excluding
`test_parallel_qe` and, at the user's subsequent request, `test_period9`,
which eliminates only three variables. The existing full period-9
benchmark, `test_qe_period9`, remains selected with `workers=0`.

The addition comprises 31 cases from 12 test functions:

- 14 basic QE cases covering both clustering modes.
- Two cases each for Davenport--Heintz, five generic quadratics, Kahan
  with traditional guards, Kahan without traditional guards, Motzkin,
  and the universally closed Motzkin formula.
- One case each for Hong's expected failure, Hong's inner quantifier,
  an invalid assumption on a bound variable, assumptions on free
  variables, and independent virtual-substitution instances.

Copied the required formula definitions and parameter matrices into
local `qe_inputs.py`, and the remaining inline inputs and expected
results into `benchmark.py`. The source revision is
`42bc75470fbd18d79b07e574e32ad5f265b7e60e` on `feature/native-dnf`;
the source `test_qe.py` SHA-256 is
`819ab523661fc90541d211456fd78504524de001ffbf49e483bba9fdb5f225f7`.
The local `qe_inputs.py` SHA-256 is
`fca3c84e40600a644ee14adff5c673f2ad844c63ccfa39dd311e4c585b68b4b0`.
No source test module is imported at runtime. The unused partial
period-9 data were omitted from the local snapshot.

Preserved source options and assertions: exact formulas, result atom
counts, expected exception types and message patterns, and the separate
assumption lists of independent QE instances. Expected-error cases catch
their exception inside the timed helper so pytest-benchmark can record
the duration, then validate the exception outside timing. The independent
instance case measures its two QE calls together. All cases use one round,
one iteration, and no warmup; formula construction and assertions remain
outside timing. Redlog remains excluded.

Both backend timing tables now contain 47 cases. Their column widths were
expanded for the longer source test names; all rows fit within 80 columns.
Timings and summary values remain `--`.

Validation in `logic1_dev` passed: mypy checked all six Python files, and
pytest `--collect-only` found exactly 47 cases with the Sage backend
selected. Static comparisons verified all 14 copied global definitions,
four case matrices, inline formulas and expected results, QE arguments
and options, expected errors, and independent-instance checks against
the source. Both timing tables parse correctly and have identical rows.
No benchmark functions or QE computations were executed. The FLINT
backend was not checked.

## 2026-11-16 — Geometry doctest examples

Added all six active QE checks from
`logic1/theories/RCF/test_geometry.txt`:

- Five circumference-theorem cases: both clustering modes combined with
  `Generic.FULL` and `Generic.MONOMIAL`, plus the full-clustering monomial
  case with the explicit assumption `u1 != 0`.
- Chou 2.1 with full clustering and `Generic.MONOMIAL`.

Each case asserts the exact expected formula and the complete ordered
`qe.assumptions` list from the doctest. The MacLane QE call is commented
out in the source and remains inactive; its input formula is retained
locally without adding a benchmark or inventing an expected result.

Copied all three input formulas, the active expected results, and their
assumptions into `geometry_inputs.py`, preserving the [Stu99] reference.
The source revision is `42bc75470fbd18d79b07e574e32ad5f265b7e60e` on
`feature/native-dnf`; the source file's SHA-256 is
`9d78d8cd85bc010ea4267f4a90a5c7b3f1fceb62339d9e0bfd8bf7ae91162ea3`.
The local `geometry_inputs.py` SHA-256 is
`4d5392ad423dbf22f4546007fde8b516956db3577c962e28b1855ec278fba303`.
No source data file is read at runtime.

The geometry fixture gives each case a fresh `VV.push()` scope and restores
it with `VV.pop()` in a `finally` block. Chou retains its explicit cache
clear before input construction. Variable setup, formula and expected-result
construction, and both result assertions are outside the timed QE call.
Each case uses one round, one iteration, and no warmup. Redlog is excluded.

Both backend tables now contain 53 cases, with matching rows and all
timings and summaries still `--`. Mypy passed for the two changed Python
modules. Static comparisons against the parsed doctest verified all three
input formulas, six expected results and assumption lists, all option
combinations, and the explicit supplied assumption. They also checked the
fixture's scope restoration, Chou's cache setup, and the timing configuration.
Pytest `--collect-only` found exactly 53 cases with the Sage backend selected.
No benchmark functions or QE computations were executed. The FLINT backend
was not checked.

## 2026-11-16 — Reference timings on experiment/no-lru

Collected reference timings on `experiment/no-lru` at revision
`c9ef4ae554dfd5e0171b9cde89d4edeb30ed9629`. The accepted Sage and FLINT
runs each passed all 53 cases, including the exact geometry results,
generic assumptions, MTP-3's 48-atom result, and expected-error checks.
The docstring tables now contain these timings in seconds to six decimal
places. The sums were computed from unrounded per-case `stats.mean` values
before formatting.

| Backend | Cases | Sum (s) |
|---|---:|---:|
| Sage backend | 53 | 25.837317 |
| FLINT backend | 53 | 26.383075 |

The accepted runs started at 09:15:50 CET (Sage) and 09:20:30 CET (FLINT).
Pytest session times were 26.61 and 26.99 seconds, respectively; these
include work outside the measured calls and differ from the table sums.
Each case has one measured round and one iteration, with no warmup.
These are single-call reference measurements, without a variance estimate.

Both runs used CPython 3.14.10 in `logic1_dev`, pytest 9.2.0,
pytest-benchmark 5.3.1, `PYTHONHASHSEED=0`, and sequential execution on an
arm64 MacBookPro18,3 running macOS 27.2.1. Backend versions were Sage 10.9
and python-flint 0.8.0 with FLINT 3.3.0. Each run used a fresh Python
process. Before pytest started, the runner verified the checkout's
`logic1.__file__`, the selected `POLYLIB`, the branch, and the revision.
The Sage backend selector was restored after each run.

### FLINT cache setup correction

The first FLINT attempt passed 52 cases. Chou failed before its timed call:
`cache_clear()` attempted to clear `_SubstValue.as_term`, whose LRU
decorator had been removed on this branch. The Sage cache registry already
reflected that removal, but the FLINT registry still listed the function.

Updated `logic1/theories/RCF/term/term_flint.py` so `_caches()` returns
only `Simplify._simpl_at`, matching the remaining cache. This fixes
`cache_clear()` and `cache_info()` bookkeeping. The change affects the
pre-timing cache setup; the timed QE and simplification implementations
are unchanged. The full FLINT suite was then rerun successfully. Its
accepted table uses only this complete second run.

The registry correction remains an uncommitted source change and is saved
as `reference-no-lru-2026-11-16-flint-setup.patch`. The accepted FLINT
reference is therefore revision `c9ef4ae` plus this setup correction.
Its metadata also records the temporary backend-selector change, which
was restored after execution. The accepted Sage run had no tracked source
changes and is unaffected by the FLINT registry correction.

### Saved results and reproduction

All results are local to this directory:

- `reference-no-lru-2026-11-16-sage.json`, `.log`, and `.metadata.json`
  contain the accepted Sage run.
- `reference-no-lru-2026-11-16-flint.json`, `.log`, and `.metadata.json`
  contain the accepted FLINT run after the setup correction.
- `reference-no-lru-2026-11-16-flint-incomplete.json`, `.log`, and
  `.metadata.json` preserve the failed first FLINT attempt. Its measurements
  are excluded from the reference tables and summaries.
- `reference-no-lru-2026-11-16-flint-setup.patch` preserves the source fix
  required for the complete FLINT run.

The metadata records package versions, exact pytest arguments, source
paths, timestamps, backend selection, and SHA-256 hashes for every Python
file in the suite. The hashes describe the files before the timing tables
were populated; only the benchmark module's docstring changed afterwards.
Benchmark files were untracked during the measurements, so Git's clean
flag for the Sage run refers to tracked files only.

To reproduce from the repository root, select the backend via the final
import in `logic1/theories/RCF/term/__init__.py`: `term_sage` for Sage or
`term_flint` for FLINT. Retain the registry correction on this branch.
The measurement commands are equivalent to:

```sh
export PYTHONPATH=. PYTHONHASHSEED=0 PYTEST_ADDOPTS=
conda run -n logic1_dev pytest \
  benchmarks/theories/RCF/tune_rcf_backends/benchmark.py \
  --benchmark-only \
  --benchmark-json=benchmarks/theories/RCF/tune_rcf_backends/reference-no-lru-2026-11-16-sage.json \
  -v --color=no --tb=short

# Select term_flint before the FLINT run.
conda run -n logic1_dev pytest \
  benchmarks/theories/RCF/tune_rcf_backends/benchmark.py \
  --benchmark-only \
  --benchmark-json=benchmarks/theories/RCF/tune_rcf_backends/reference-no-lru-2026-11-16-flint.json \
  -v --color=no --tb=short
```

Use new output filenames for later tuning runs so the reference data remain
available. Reuse these saved JSON files for table-formatting changes.

## 2026-11-16 — Remove Mean and Median

Removed the cross-benchmark Mean and Median rows from both backend summaries
and the corresponding columns from the reference summary above. Keep the
per-case timings and their sum; the heterogeneous case mix makes the removed
statistics unhelpful. Historical setup entries describe the earlier format.
The saved measurement files retain their original pytest-benchmark statistics.
No benchmarks were rerun for this change.

## 2026-11-16 — Compare feature/revise_term_sage with fixed references

The existing `experiment/no-lru` timings are now fixed reference values.
They were not recomputed. Both backend timing tables and both sum tables
in `benchmark.py` have a `Ref. (s)` column and a new `Time (s)` column for
`feature/revise_term_sage` at `4de41fbf4b01363f29ba46dd1d3c997188b71cea`.
Each backend's new cells were populated immediately after its results
were saved. All 53 cases passed separately with each backend.

| Backend | Cases | Reference sum (s) | Current sum (s) |
|---|---:|---:|---:|
| Sage backend | 53 | 25.837317 | 96.844935 |
| FLINT backend | 53 | 26.383075 | 34.182663 |

Runs started at 09:43:56 CET (Sage) and 09:45:37 CET (FLINT).
Pytest session durations were 99.05 and 34.89 seconds, respectively.
The table sums use unrounded per-case `stats.mean` values and exclude
setup and assertion time. These are single-call measurements, with no
variance estimate.

The two runs used fresh Python processes, sequential execution,
`PYTHONHASHSEED=0`, one round, one iteration, and no warmup. Package versions
and the machine matched the reference runs: CPython 3.14.10, Sage 10.9,
python-flint 0.8.0, FLINT 3.3.0, pytest 9.2.0, pytest-benchmark 5.3.1,
and macOS 27.2.1 on arm64 MacBookPro18,3.

Each backend ran in a temporary copy of the tracked source, compiled
extension, and local benchmark suite, with a separate temporary Sage user
directory. `PYTHONPATH` selected the copy. Before pytest started, the runner
verified the resolved `logic1.__file__` and `POLYLIB`. The only source
adjustments in the copies selected the backend through `RCF/term.py`,
`RCF/atomic.py`, and `RCF/types.py`. The original checkout was not switched.

Saved results are `revise-term-sage-2026-11-16-sage.json` and
`revise-term-sage-2026-11-16-flint.json`, with matching `.log` and
`.metadata.json` files. Metadata includes the revision, selected imports,
Python paths, timestamps, environment, pytest arguments, suite hashes,
and successful exit status. Input-file hashes match the reference runs.
Only the benchmark module's docstring changed while these runs were made.

To reproduce a new measurement on this branch, prepare a temporary project
copy including this untracked suite and the compiled extension. Select the
same backend in all three re-export files above, using
`from logic1.theories.RCF.<backend>.<module> import *`. From the copy's root,
set `PYTHONPATH` to its absolute path, set `DOT_SAGE` to a fresh temporary
directory, set `PYTHONHASHSEED=0`, and clear `PYTEST_ADDOPTS`. Verify the
imported package path and backend, then run:

```sh
pytest benchmarks/theories/RCF/tune_rcf_backends/benchmark.py \
  --benchmark-only --benchmark-json=<new-result-file>.json \
  -v --color=no --tb=short
```

Use the `logic1_dev` environment and run the backends sequentially.
Always use new output filenames. Reuse the reference JSON for presentation
changes; do not rerun or overwrite the reference measurements.

Validation checked all 106 new timings and all 106 reference timings
against their saved JSON, plus all four sums. Reference artifacts remained
byte-for-byte unchanged. All four grid tables have aligned borders and
columns, and the docstring stays within 80 columns. The benchmark module's
executable AST is unchanged.

## 2026-11-16 — Direct ring-name metadata lookup

Recomputed all 53 cases with each backend after replacing generator
formatting with parent metadata lookup. The new `Names (s)` columns in
both detailed tables and both sum tables record this run. The existing
`Ref. (s)` and `Time (s)` measurements remain unchanged. Each backend's
new column was populated as soon as its completed results were saved.

| Backend | Cases | Previous sum (s) | Names sum (s) | Reduction |
|---|---:|---:|---:|---:|
| Sage backend | 53 | 96.844935 | 54.697836 | 43.5% |
| FLINT backend | 53 | 34.182663 | 24.416212 | 28.6% |

Sage started at 10:24:53 CET; FLINT started at 10:25:52 CET.
The pytest sessions took 56.81 and 24.99 seconds, respectively.
All 106 cases passed their existing assertions. The sums above use the
unrounded per-case `stats.mean` values, excluding setup and assertions.
These remain single-call measurements, with no variance estimate.

The measured source is `feature/revise_term_sage` at
`4de41fbf4b01363f29ba46dd1d3c997188b71cea` plus the uncommitted changes
saved in `ring-names-2026-11-16.patch`. The patch includes direct name
lookup in both backends, metadata-based filtering of Sage's reserved
generator, the abstract `get_names()` contract, reuse by `Ring.__repr__`,
and the Sage typing stub. No other proposed optimizations are included.

Saved artifacts:

- `ring-names-2026-11-16-sage.json`, `.log`, and `.metadata.json`.
- `ring-names-2026-11-16-flint.json`, `.log`, and `.metadata.json`.
- `ring-names-2026-11-16.patch`, with its SHA-256 in both metadata files.

The metadata also preserves hashes of all four modified source files,
suite hashes, timestamps, backend imports, Python paths, environment,
pytest arguments, and successful exit status. Package versions and
platform match the previous run. All input-file hashes are unchanged.

Both backends ran sequentially in fresh processes and isolated source
copies, with `PYTHONHASHSEED=0`, one round, one iteration, and no warmup.
The imported package path and selected backend were verified before each
run. The checkout's backend selection was preserved.

To reproduce, prepare an isolated copy of the revision above and apply
the saved patch. Include this benchmark directory and compile or copy the
matching extension. Select the same backend in `RCF/term.py`,
`RCF/atomic.py`, and `RCF/types.py`. Use the `logic1_dev` environment and
the previous section's environment setup and pytest command, with a new
output filename. Repeat sequentially for the other backend.

Validation compared every displayed timing and all six sums against the
saved JSON. All prior result artifacts remained byte-for-byte unchanged.
All four grid tables parse as reStructuredText, and the module docstring
stays within 80 columns by wrapping long benchmark names within cells.
Row order and the benchmark module's executable AST are unchanged.

## 2026-11-16 — Refresh the final timing columns

Recomputed all 53 cases with each backend at the clean tracked revision
`f96b90804b2c47b2e8795691840ecbe23dccb72b` on `feature/revise_term_sage`.
In both detailed tables and both sum tables, `New (s)` replaces the last
column, previously `Names (s)`. The `Ref. (s)` and `Time (s)` columns are
unchanged. The superseded ring-name measurements remain in their saved
artifacts and the preceding record. Each backend's cells were populated
as soon as its completed results were saved.

| Backend | Cases | Previous Names sum (s) | New sum (s) |
|---|---:|---:|---:|
| Sage backend | 53 | 54.697836 | 42.681679 |
| FLINT backend | 53 | 24.416212 | 18.981780 |

Sage started at 12:19:21 CET; FLINT started at 12:20:08 CET.
The pytest sessions took 44.37 and 19.52 seconds, respectively.
All 106 cases passed their existing assertions. Sums use unrounded
per-case `stats.mean` values and exclude setup and assertions. These
remain single-call measurements, with no variance estimate.

Both backends ran sequentially in fresh processes and isolated source
copies, with one round, one iteration, no warmup, `PYTHONHASHSEED=0`,
and an empty `PYTEST_ADDOPTS`. Input hashes, package versions, and the
platform match the preceding run. The imported package path and backend
were verified before each run. Backend selection changed only in the
isolated copies; the checkout's selection was preserved.

Saved results are `optimized-2026-11-16-sage.json` and
`optimized-2026-11-16-flint.json`, with matching `.log` and
`.metadata.json` files. Metadata preserves the revision, source and input
hashes, timestamps, selected imports, Python paths, environment, pytest
arguments, and successful exit status. Only the benchmark docstring
changed between the two suite copies as completed results were inserted.

To reproduce, prepare an isolated copy of the revision above, including
this benchmark suite and its matching compiled extension. Follow the
backend selection, environment setup, and pytest command documented
above, using the `logic1_dev` environment and fresh output filenames.
Run the backends sequentially. Reuse saved JSON for presentation changes.

Validation checked all 106 new timings and both new sums against their
saved JSON. The earlier table columns, row order, and all prior result
artifacts are unchanged. All four tables parse as reStructuredText,
the module docstring stays within 80 columns, and its executable AST
is unchanged. Source hashes match the checkout apart from the three
backend selectors in each isolated copy.

## 2026-11-16 — Release v0.3.1 timings

Recomputed all 53 cases with each backend at release tag `v0.3.1`,
revision `36a0637328d539ec88b45cd6ca894b407d1b1b18` (detached HEAD).
Tracked source was clean. Added `v0.3.1` as the first timing column,
immediately after the benchmark name, in both detailed tables and both
sum tables. All three existing timing columns and their provenance remain
unchanged. Each backend's new cells were populated when its run finished.

| Backend | Cases | v0.3.1 sum (s) |
|---|---:|---:|
| Sage backend | 53 | 27.971006 |
| FLINT backend | 53 | 28.138698 |

Sage started at 13:21:58 CET; FLINT started at 13:22:29 CET.
The pytest sessions took 28.67 and 28.70 seconds, respectively.
All 106 cases passed their existing assertions. Sums use unrounded
per-case `stats.mean` values, excluding setup and assertions. These
remain single-call measurements, with no variance estimate.

Both backends ran sequentially in fresh processes and isolated copies,
with one round, one iteration, no warmup, `PYTHONHASHSEED=0`, and an empty
`PYTEST_ADDOPTS`. Inputs, package versions, and the machine matched the
preceding measurements. The compiled range extension was reused: its
Cython source is unchanged between the preceding revision and this tag.

This release selects its backend in `RCF/term/__init__.py`, using
`from logic1.theories.RCF.term.term_sage import *` or the corresponding
`term_flint` import. Only that selector was changed in the isolated copies.
The package path, backend, and Logic1 version were verified before pytest.
The checkout's source and backend selection remain unchanged.

The release requires distribution metadata during import. Initial attempts
stopped before pytest because the isolated copies lacked it; their logs
are retained as `release-v0.3.1-2026-11-16-<backend>-import-failed.log`.
For the successful runs, `python cython-setup.py egg_info` generated the
metadata before importing Logic1. Because the copies omit `.git`, this
used `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LOGIC1=0.3.1`, matching the tag.
No benchmark or release implementation was changed for compatibility.

Saved results are `release-v0.3.1-2026-11-16-sage.json` and
`release-v0.3.1-2026-11-16-flint.json`, with matching `.log` and
`.metadata.json` files. Metadata includes the tag and revision, verified
version, backend selector, source and extension hashes, input hashes,
environment, timestamps, pytest arguments, and successful exit status.

To reproduce, prepare an isolated copy of the tag, including this suite
and a matching compiled extension. Generate package metadata and select
the backend as described above. Use the earlier environment setup and
pytest command in `logic1_dev`, with a fresh output filename for each
backend. Run sequentially and preserve the saved measurements.

Validation checked all 106 new cells and both sums against saved JSON.
Existing values, row order, and prior result artifacts are unchanged.
All four tables parse as reStructuredText. Benchmark names wrap within
the narrower cells to keep the docstring within 80 columns. The benchmark
module's executable AST and the tracked checkout source are unchanged.

## 2026-11-20 — Range intersections at ba22374c

The rightmost `rev_term_sage` column in each detailed table and sum table
records `feature/revise_term_sage` at
`ba22374ce900ac8de7032d932a483bccc81987ca`. Each backend passed all
53 examples using one timed call per example and no warmup.

| Backend | Start (CET) | Sum of timed calls (s) | Pytest session (s) |
|---|---|---:|---:|
| Sage | 10:44:27 | 29.843486 | 31.32 |
| FLINT | 10:45:00 | 15.342772 | 15.84 |

The runs used the sequential pytest command and environment documented
above. Each backend ran in a fresh process from an archive of the recorded
commit with the local benchmark suite, compiled range extension, and
corresponding backend imports. The package versions and input files match
the preceding measurements. Sums use the unrounded per-case times.

The raw results are `rev-term-sage-ba22374c-2026-11-20-sage.json` and
`rev-term-sage-ba22374c-2026-11-20-flint.json`. Their matching `.log`
and `.metadata.json` files record test outcomes, commands, source hashes,
and the verified backend and import path.

## 2026-11-20 — Atom simplification at 1fa55526

The final column records all 53 benchmarks on each backend at
`1fa55526deb7203a6af10818c84ff30fa3d0de66` on `feature/revise_term_sage`.
Both runs passed. Each case used one round and one iteration with no
warmup. The sums use the unrounded per-case `stats.mean` values.

| Backend | Start (CET) | Sum of timed calls (s) | Pytest session (s) |
|---|---|---:|---:|
| Sage | 11:49:00 | 21.913841 | 23.24 |
| FLINT | 11:49:24 | 13.829683 | 14.33 |

The runs followed the sequential procedure above with the same inputs,
environment, and timing options as the `ba22374c` measurements. Each
backend ran in its own source copy and process with `PYTHONHASHSEED=0`.
The JSON results, pytest logs, and metadata use the filename prefix
`rev-term-sage-1fa55526-2026-11-20-` followed by `sage` or `flint`.

## 2026-11-23 — FLINT backend term reduction at 10bf69e8

The new rightmost column in each benchmark and summary table records
`10bf69e84de2239bf23a966576a4c5b92070724e` on `feature/revise_term_sage`.
Each backend ran all 53 cases sequentially in an isolated source copy,
using one timed call per case, no warmup, and `PYTHONHASHSEED=0`.
Both runs passed. Sums use the unrounded per-case times.

| Backend | Start (CET) | Sum of timed calls (s) | Pytest session (s) |
|---|---|---:|---:|
| Sage | 10:26:38 | 20.588785 | 21.95 |
| FLINT | 10:27:01 | 12.533376 | 13.09 |

The raw JSON, pytest logs, and metadata use the filename prefix
`rev-term-sage-10bf69e8-2026-11-23-` followed by `sage` or `flint`.

## 2026-11-23 — FLINT coefficient extraction at aa1dea3f

The new rightmost column in each benchmark and summary table records
`aa1dea3f9348b7f9bd236b72c460ceb064bab1c5` on `feature/revise_term_sage`.
This is the coefficient-extraction revision preceding the term-reduction
change measured at `10bf69e8`.
Each backend ran all 53 cases sequentially in an isolated source copy,
using one timed call per case, no warmup, and `PYTHONHASHSEED=0`.
Both runs passed. Sums use the unrounded per-case times.

| Backend | Start (CET) | Sum of timed calls (s) | Pytest session (s) |
|---|---|---:|---:|
| Sage | 10:37:58 | 22.489393 | 23.98 |
| FLINT | 10:38:23 | 13.085915 | 13.79 |

The raw JSON, pytest logs, and metadata use the filename prefix
`rev-term-sage-aa1dea3f-2026-11-23-` followed by `sage` or `flint`.

## 2026-11-25 — Develop at 5eec5192

The rightmost `develop` column in both backend tables records commit
`5eec51928e3a1252a9adbc74c958e35f2676203a`. Each backend passed all 53
cases. The totals sum the unrounded per-case `stats.mean` values.

| Backend | Start (CET) | Sum of timed calls (s) | Pytest session (s) |
|---|---|---:|---:|
| Sage | 13:48:01 | 14.895987 | 18.35 |
| FLINT | 13:48:21 | 11.673256 | 12.43 |

The Sage and FLINT backends ran sequentially in fresh `logic1_dev`
processes from separate archives of this revision. Each run used the
matching compiled range extension, a fresh `DOT_SAGE`, `PYTHONHASHSEED=0`,
and an empty `PYTEST_ADDOPTS`. Each case timed one invocation without
warmup. The FLINT copy selected its backend in the `term.py`, `atomic.py`,
and `types.py` wrappers. Both imports and backend selections were verified.

The local `.benchmarks/` directory holds the raw JSON, pytest logs, and
metadata under the prefix `develop-5eec5192-2026-11-25-` followed by
`sage` or `flint`. The metadata records the command, package versions,
source adjustments, and input and extension hashes for each run.
