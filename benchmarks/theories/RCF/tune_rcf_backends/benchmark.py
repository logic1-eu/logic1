"""Pytest benchmarks for tuning the RCF backends across Git branches.

Exclude all Redlog-related benchmarks, including indirect Redlog calls and
Redlog-based result checks. This applies to all future additions to the suite.

Once the intended Git branch is selected, run sequentially with
``pytest-benchmark`` from this directory::

    export PYTHONPATH=../../../.. PYTHONHASHSEED=0
    pytest benchmark.py --benchmark-only --benchmark-json=results.json

Pass the filename explicitly because it does not match pytest's default
discovery patterns. ``PYTHONPATH`` selects the Logic1 code in this checkout.

The 12 motor cases exclude ``series12``, the slowest in the earlier Sage run.
They use the local snapshot in ``motor_inputs.py`` and call
``simplify(formula)`` with its default settings. Expected result sizes are
stored below in ``EXPECTED_OUTPUT_ATOMS``. They correspond to the defaults
``implicit_ranges=True, substitute=2``. See ``benchmark.md`` for provenance.

The period-9 case uses the local snapshot in ``period9_inputs.py`` and calls
``qe(PERIOD9_INPUT, workers=0)``. It checks the known input size of 38 atoms
and the expected result ``T``.

The MTP-2 cases use the local builder in ``mtp2_inputs.py`` with ``k=3`` and
``k=4``. They call ``qe`` with its default settings and assert the known
output sizes of 36 and 160 atoms, respectively.

The MTP-3 case uses the local builder in ``mtp3_inputs.py`` with ``k=2`` and
calls ``qe`` with its default settings. It checks the input size of 20 atoms
and a quantifier-free result of 48 atom occurrences, observed with the Sage
backend. The original benchmark's bounds for ``k=3`` do not apply here.

The source QE examples are copied locally from
``logic1/theories/RCF/test_qe.py``, excluding ``test_parallel_qe`` and the
three-variable ``test_period9``. They preserve both clustering modes, exact
results, known result sizes, expected errors, and assumption checks. Their
formula data and parameter matrices are stored in ``qe_inputs.py``.

The six active QE checks from ``test_geometry.txt`` use local builders in
``geometry_inputs.py``. They preserve the exact results and assumption lists
for five circumference configurations and Chou 2.1. Each case uses an isolated
variable scope; Chou also clears caches before input construction. The source's
commented-out MacLane QE call remains inactive, with its input retained locally.

Each case uses one round and one iteration, with no warmup. Formula
construction and assertions are outside timing. Expected-error cases catch
the exception inside the timed call and check its type and message afterwards.
The independent-instance case times its two QE calls together.

The v0.3.1 columns measure release tag v0.3.1 at 36a0637, in seconds.
Preserve the no-lru columns as fixed reference measurements; do not rerun
them. The rev_term_sage columns measure feature/revise_term_sage at
4de41fbf and aa1dea3f, from left to right.
The superseded Names (s) measurements remain in the saved ring-names files.
Long benchmark names continue on the next line within the same cell.
Maintain the backend tables and summaries from saved JSON results.
Record each benchmark's time per invocation in seconds (``stats.mean``;
with one round and one iteration, this is the single measured duration).
Compute the sum of those per-benchmark times separately for each backend
before rounding for display. The sum is not the elapsed pytest session time.
Use the same cases and options when comparing branches. Preserve the date,
backend, revision, environment, and command alongside each set of measurements.

Sage backend
============

v0.3.1: release tag v0.3.1 @ 36a0637 (detached HEAD).
Measurement date: 2026-11-16 13:21:58 CET.
Results: release-v0.3.1-2026-11-16-sage.json.
Metadata: release-v0.3.1-2026-11-16-sage.metadata.json.
Same environment and timing options; 53 cases passed.

Reference measurement date: 2026-11-16 09:15:50 CET.
Git branch and revision: experiment/no-lru @ c9ef4ae.
Environment: CPython 3.14.10; Sage 10.9.
Machine: MacBookPro18,3 (arm64); macOS 27.2.1.
pytest 9.2.0; pytest-benchmark 5.3.1; PYTHONHASHSEED=0.
Command/options: sequential; --benchmark-only; see benchmark.md.
Results: reference-no-lru-2026-11-16-sage.json.
Metadata: reference-no-lru-2026-11-16-sage.metadata.json.



rev_term_sage: feature/revise_term_sage @ 4de41fb.
Measurement date: 2026-11-16 09:43:56 CET.
Results: revise-term-sage-2026-11-16-sage.json.
Metadata: revise-term-sage-2026-11-16-sage.metadata.json.
Same environment and timing options as the reference; 53 cases passed.


rev_term_sage: feature/revise_term_sage @ f96b908.
Measurement date: 2026-11-16 12:19:21 CET.
Results: optimized-2026-11-16-sage.json.
Metadata: optimized-2026-11-16-sage.metadata.json.
Same environment and timing options; 53 cases passed.

rev_term_sage: feature/revise_term_sage @ ba22374c.
Measurement date: 2026-11-20 10:44:27 CET.
Results: rev-term-sage-ba22374c-2026-11-20-sage.json.
Metadata: rev-term-sage-ba22374c-2026-11-20-sage.metadata.json.
All 53 cases passed.

rev_term_sage: feature/revise_term_sage @ 1fa55526.
Measurement date: 2026-11-20 11:49:00 CET.
Results: rev-term-sage-1fa55526-2026-11-20-sage.json.
Metadata: rev-term-sage-1fa55526-2026-11-20-sage.metadata.json.
All 53 cases passed.

rev_term_sage: feature/revise_term_sage @ aa1dea3f.
Measurement date: 2026-11-23 10:37:58 CET.
Results: rev-term-sage-aa1dea3f-2026-11-23-sage.json.
Metadata: rev-term-sage-aa1dea3f-2026-11-23-sage.metadata.json.
All 53 cases passed.

+------------------------------+---------+---------+-------------+-------------+
|Benchmark                     |v0.3.1   |no-lru   |rev_term_sage|rev_term_sage|
|(all times in s)              |         |c9ef4ae  |4de41fbf     |aa1dea3f     |
+==============================+=========+=========+=============+=============+
|test_simplify_motor[series1]  | 1.002096| 1.027180|     2.890388|     0.696996|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series2]  | 1.622303| 1.574285|     4.474376|     1.043517|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series3]  | 0.121328| 0.125301|     0.438971|     0.092552|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series4]  | 0.350288| 0.352492|     1.255630|     0.260199|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series5]  | 0.140649| 0.142482|     0.410399|     0.082908|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series6]  | 1.211226| 1.168199|     3.898222|     0.863429|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series7]  | 0.320828| 0.283636|     0.975333|     0.201298|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series8]  | 0.582143| 0.523519|     1.539615|     0.306835|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series9]  | 0.236007| 0.219884|     0.738029|     0.147307|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series10] | 0.540086| 0.477032|     1.492438|     0.339311|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series11] | 0.182445| 0.166281|     0.600621|     0.129310|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series13] | 0.437828| 0.403736|     1.359237|     0.299849|
+------------------------------+---------+---------+-------------+-------------+
|test_qe_period9               |10.195598| 9.043579|    28.591898|     6.764979|
+------------------------------+---------+---------+-------------+-------------+
|test_qe_mtp2[k=3]             | 0.194394| 0.187705|     1.370691|     0.558164|
+------------------------------+---------+---------+-------------+-------------+
|test_qe_mtp2[k=4]             | 1.428544| 1.316243|    10.204399|     2.620699|
+------------------------------+---------+---------+-------------+-------------+
|test_qe_mtp3[k=2]             | 0.229032| 0.183879|     1.555625|     1.101206|
+------------------------------+---------+---------+-------------+-------------+
|test_assumption_on_bound      | 0.005987| 0.007143|     0.010420|     0.007795|
|_variable                     |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_assumptions_on_free      | 0.010836| 0.011298|     0.028964|     0.009992|
|_variables                    |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-1-none]     | 0.008227| 0.008151|     0.019609|     0.006346|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-1-full]     | 0.003324| 0.003597|     0.013865|     0.003404|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-2-none]     | 0.014801| 0.017999|     0.060742|     0.020853|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-2-full]     | 0.009832| 0.010506|     0.039381|     0.008695|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-3-none]     | 0.007533| 0.007622|     0.025107|     0.007519|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-3-full]     | 0.005140| 0.005459|     0.019620|     0.004220|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-4-none]     | 0.023000| 0.023424|     0.036924|     0.015287|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-4-full]     | 0.007141| 0.007674|     0.023710|     0.005586|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-5-none]     | 0.008120| 0.008334|     0.024325|     0.006200|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-5-full]     | 0.006772| 0.007182|     0.023074|     0.004824|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-6-none]     | 0.011053| 0.011288|     0.032857|     0.010583|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-6-full]     | 0.011519| 0.010069|     0.032304|     0.007404|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-7-none]     | 0.046348| 0.043615|     0.162074|     0.041137|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-7-full]     | 0.023901| 0.027372|     0.092726|     0.020230|
+------------------------------+---------+---------+-------------+-------------+
|test_davenport_heintz         | 0.086964| 0.092494|     0.223738|     0.098115|
|[Clustering.NONE]             |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_davenport_heintz         | 0.066707| 0.070247|     0.211557|     0.096729|
|[Clustering.FULL]             |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_five_generic_quadratics  | 1.911995| 2.076225|    10.616672|     1.938144|
|[none]                        |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_five_generic_quadratics  | 1.133126| 1.244261|     6.063078|     0.962062|
|[full]                        |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_hong_failure             | 0.099897| 0.099818|     0.209993|     0.063842|
+------------------------------+---------+---------+-------------+-------------+
|test_hong_inner_quantifier    | 0.086757| 0.058659|     0.146789|     0.032744|
+------------------------------+---------+---------+-------------+-------------+
|test_independent_virtual      | 0.044071| 0.031518|     0.077307|     0.031917|
|_substitution_instances       |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_kahan_traditional_guards | 0.351386| 0.326326|     0.898689|     0.215141|
|_fail[Clustering.NONE]        |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_kahan_traditional_guards | 0.175086| 0.165404|     0.399149|     0.084849|
|_fail[Clustering.FULL]        |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_kahan_without_traditional| 0.843740| 0.802211|     2.821527|     0.443768|
|_guards[none]                 |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_kahan_without_traditional| 0.420872| 0.396537|     1.353496|     0.209852|
|_guards[full]                 |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_motzkin[none]            | 0.057959| 0.052064|     0.133128|     0.025506|
+------------------------------+---------+---------+-------------+-------------+
|test_motzkin[full]            | 0.041698| 0.040119|     0.100138|     0.018713|
+------------------------------+---------+---------+-------------+-------------+
|test_motzkin_closed           | 0.093475| 0.083124|     0.218521|     0.041636|
|[Clustering.NONE]             |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_motzkin_closed           | 0.075165| 0.072104|     0.187957|     0.043495|
|[Clustering.FULL]             |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_chou_2_1        | 0.137696| 0.097920|     0.358743|     0.111569|
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 0.990506| 0.796390|     2.702845|     0.685619|
|[none-full]                   |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 1.491494| 1.224289|     5.168980|     1.098792|
|[none-monomial]               |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 0.228864| 0.181277|     0.589967|     0.179829|
|[full-full]                   |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 0.306484| 0.251693|     0.939295|     0.198989|
|[full-monomial]               |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 0.328735| 0.268472|     0.981795|     0.219447|
|[full-monomial-assume-u1]     |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+

Baseline benchmarks measured: 53 (all assertions passed).

+------------------------------+---------+---------+-------------+-------------+
|Summary                       |v0.3.1   |no-lru   |rev_term_sage|rev_term_sage|
|(all times in s)              |         |c9ef4ae  |4de41fbf     |aa1dea3f     |
+==============================+=========+=========+=============+=============+
|Sum                           |27.971006|25.837317|    96.844935|    22.489393|
+------------------------------+---------+---------+-------------+-------------+

FLINT backend
=============

v0.3.1: release tag v0.3.1 @ 36a0637 (detached HEAD).
Measurement date: 2026-11-16 13:22:29 CET.
Results: release-v0.3.1-2026-11-16-flint.json.
Metadata: release-v0.3.1-2026-11-16-flint.metadata.json.
Same environment and timing options; 53 cases passed.

Reference measurement date: 2026-11-16 09:20:30 CET.
Git branch and revision: experiment/no-lru @ c9ef4ae.
Environment: CPython 3.14.10; python-flint 0.8.0; FLINT 3.3.0.
Machine: MacBookPro18,3 (arm64); macOS 27.2.1.
pytest 9.2.0; pytest-benchmark 5.3.1; PYTHONHASHSEED=0.
Command/options: sequential; --benchmark-only; see benchmark.md.
Results: reference-no-lru-2026-11-16-flint.json.
Metadata: reference-no-lru-2026-11-16-flint.metadata.json.
Includes the FLINT cache-registry setup fix documented in benchmark.md.



rev_term_sage: feature/revise_term_sage @ 4de41fb.
Measurement date: 2026-11-16 09:45:37 CET.
Results: revise-term-sage-2026-11-16-flint.json.
Metadata: revise-term-sage-2026-11-16-flint.metadata.json.
Same environment and timing options as the reference; 53 cases passed.


rev_term_sage: feature/revise_term_sage @ f96b908.
Measurement date: 2026-11-16 12:20:08 CET.
Results: optimized-2026-11-16-flint.json.
Metadata: optimized-2026-11-16-flint.metadata.json.
Same environment and timing options; 53 cases passed.

rev_term_sage: feature/revise_term_sage @ ba22374c.
Measurement date: 2026-11-20 10:45:00 CET.
Results: rev-term-sage-ba22374c-2026-11-20-flint.json.
Metadata: rev-term-sage-ba22374c-2026-11-20-flint.metadata.json.
All 53 cases passed.

rev_term_sage: feature/revise_term_sage @ 1fa55526.
Measurement date: 2026-11-20 11:49:24 CET.
Results: rev-term-sage-1fa55526-2026-11-20-flint.json.
Metadata: rev-term-sage-1fa55526-2026-11-20-flint.metadata.json.
All 53 cases passed.

rev_term_sage: feature/revise_term_sage @ aa1dea3f.
Measurement date: 2026-11-23 10:38:23 CET.
Results: rev-term-sage-aa1dea3f-2026-11-23-flint.json.
Metadata: rev-term-sage-aa1dea3f-2026-11-23-flint.metadata.json.
All 53 cases passed.

+------------------------------+---------+---------+-------------+-------------+
|Benchmark                     |v0.3.1   |no-lru   |rev_term_sage|rev_term_sage|
|(all times in s)              |         |c9ef4ae  |4de41fbf     |aa1dea3f     |
+==============================+=========+=========+=============+=============+
|test_simplify_motor[series1]  | 0.660063| 0.643941|     0.863322|     0.453404|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series2]  | 1.062956| 1.029668|     1.396427|     0.737711|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series3]  | 0.090224| 0.083944|     0.117437|     0.064090|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series4]  | 0.289109| 0.262963|     0.376257|     0.187783|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series5]  | 0.090553| 0.089396|     0.134575|     0.060653|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series6]  | 0.849385| 0.865585|     1.300637|     0.616537|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series7]  | 0.205839| 0.201332|     0.309181|     0.146571|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series8]  | 0.360583| 0.348734|     0.487935|     0.241396|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series9]  | 0.171294| 0.163963|     0.240400|     0.116049|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series10] | 0.377428| 0.364058|     0.500703|     0.263242|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series11] | 0.137227| 0.135961|     0.192816|     0.094207|
+------------------------------+---------+---------+-------------+-------------+
|test_simplify_motor[series13] | 0.318145| 0.318889|     0.421317|     0.251100|
+------------------------------+---------+---------+-------------+-------------+
|test_qe_period9               | 9.029642| 7.423715|     9.283529|     3.947003|
+------------------------------+---------+---------+-------------+-------------+
|test_qe_mtp2[k=3]             | 0.284234| 0.277533|     0.479688|     0.148867|
+------------------------------+---------+---------+-------------+-------------+
|test_qe_mtp2[k=4]             | 3.198695| 3.199911|     4.551007|     1.149665|
+------------------------------+---------+---------+-------------+-------------+
|test_qe_mtp3[k=2]             | 0.212606| 0.211908|     0.420652|     0.175201|
+------------------------------+---------+---------+-------------+-------------+
|test_assumption_on_bound      | 0.003704| 0.001855|     0.004169|     0.003667|
|_variable                     |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_assumptions_on_free      | 0.005920| 0.005938|     0.008252|     0.004545|
|_variables                    |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-1-none]     | 0.003839| 0.004307|     0.005239|     0.003244|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-1-full]     | 0.003019| 0.004009|     0.004700|     0.002455|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-2-none]     | 0.014456| 0.014889|     0.016738|     0.008300|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-2-full]     | 0.010391| 0.010374|     0.014554|     0.006388|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-3-none]     | 0.005215| 0.005452|     0.007365|     0.003831|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-3-full]     | 0.004815| 0.005364|     0.006145|     0.003136|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-4-none]     | 0.007298| 0.007538|     0.009942|     0.004163|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-4-full]     | 0.006283| 0.006555|     0.008438|     0.003401|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-5-none]     | 0.006914| 0.006235|     0.007421|     0.003452|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-5-full]     | 0.006264| 0.005613|     0.008143|     0.003590|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-6-none]     | 0.008316| 0.008800|     0.010189|     0.004867|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-6-full]     | 0.008203| 0.009846|     0.010583|     0.004257|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-7-none]     | 0.045375| 0.048493|     0.052569|     0.032378|
+------------------------------+---------+---------+-------------+-------------+
|test_basic_qe[phi-7-full]     | 0.029812| 0.033441|     0.036072|     0.012065|
+------------------------------+---------+---------+-------------+-------------+
|test_davenport_heintz         | 0.052676| 0.055166|     0.066317|     0.030497|
|[Clustering.NONE]             |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_davenport_heintz         | 0.057523| 0.060977|     0.068777|     0.030692|
|[Clustering.FULL]             |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_five_generic_quadratics  | 2.901267| 2.979112|     3.910935|     1.322188|
|[none]                        |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_five_generic_quadratics  | 1.581879| 1.617182|     2.208257|     0.784487|
|[full]                        |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_hong_failure             | 0.071342| 0.071023|     0.082736|     0.030783|
+------------------------------+---------+---------+-------------+-------------+
|test_hong_inner_quantifier    | 0.046889| 0.043441|     0.055981|     0.020581|
+------------------------------+---------+---------+-------------+-------------+
|test_independent_virtual      | 0.029416| 0.028814|     0.032654|     0.010931|
|_substitution_instances       |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_kahan_traditional_guards | 0.361088| 0.350765|     0.364846|     0.122101|
|_fail[Clustering.NONE]        |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_kahan_traditional_guards | 0.213767| 0.203267|     0.187636|     0.068644|
|_fail[Clustering.FULL]        |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_kahan_without_traditional| 0.940220| 0.855105|     1.185471|     0.296428|
|_guards[none]                 |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_kahan_without_traditional| 0.436790| 0.421871|     0.471263|     0.205647|
|_guards[full]                 |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_motzkin[none]            | 0.047881| 0.044601|     0.052332|     0.016305|
+------------------------------+---------+---------+-------------+-------------+
|test_motzkin[full]            | 0.036870| 0.034890|     0.042935|     0.012963|
+------------------------------+---------+---------+-------------+-------------+
|test_motzkin_closed           | 0.084743| 0.080751|     0.098226|     0.028007|
|[Clustering.NONE]             |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_motzkin_closed           | 0.069756| 0.068164|     0.081807|     0.023593|
|[Clustering.FULL]             |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_chou_2_1        | 0.093974| 0.092301|     0.107268|     0.038398|
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 0.914798| 0.904274|     1.014373|     0.359924|
|[none-full]                   |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 1.775590| 1.753051|     1.830043|     0.596346|
|[none-monomial]               |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 0.212997| 0.210670|     0.247507|     0.086350|
|[full-full]                   |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 0.340142| 0.349699|     0.379916|     0.123172|
|[full-monomial]               |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+
|test_geometry_circumference   | 0.361282| 0.357743|     0.406980|     0.120661|
|[full-monomial-assume-u1]     |         |         |             |             |
+------------------------------+---------+---------+-------------+-------------+

Baseline benchmarks measured: 53 (all assertions passed).

+------------------------------+---------+---------+-------------+-------------+
|Summary                       |v0.3.1   |no-lru   |rev_term_sage|rev_term_sage|
|(all times in s)              |         |c9ef4ae  |4de41fbf     |aa1dea3f     |
+==============================+=========+=========+=============+=============+
|Sum                           |28.138698|26.383075|    34.182663|    13.085915|
+------------------------------+---------+---------+-------------+-------------+

"""

from collections.abc import Iterator
import re
from typing import Any

import pytest
from pytest_benchmark.fixture import BenchmarkFixture

from logic1.firstorder import All, And, Ex, Implies, Or, T
from logic1.support.excepthook import NoTraceException
from logic1.theories.RCF import Clustering, Generic, VV, cache_clear, qe
from logic1.theories.RCF.qe import VirtualSubstitution
from logic1.theories.RCF.simplify import simplify
from logic1.theories.RCF.types import Formula

from geometry_inputs import chou_2_1_case, circumference_case
from motor_inputs import MOTOR_SERIES
from mtp2_inputs import mtp2
from mtp3_inputs import mtp3
from period9_inputs import PERIOD9_INPUT, PERIOD9_INPUT_ATOMS
from qe_inputs import (BASIC_QE_CASES, CLUSTERING_CHOICES, FIVE_GENERIC_CASES,
                       KAHAN_CASES, MOTZKIN_CASES, a, b, c, d, ellipse, five_generic,
                       motzkin, x, y)


# Default settings: implicit_ranges=True, substitute=2 (the T/2 column).
EXPECTED_OUTPUT_ATOMS = {
    "series1": 491,
    "series2": 801,
    "series3": 72,
    "series4": 184,
    "series5": 132,
    "series6": 412,
    "series7": 135,
    "series8": 242,
    "series9": 127,
    "series10": 413,
    "series11": 140,
    "series13": 294,
}

CASES = tuple(
    pytest.param(formula, expected_input_atoms, EXPECTED_OUTPUT_ATOMS[name], id=name)
    for name, formula, expected_input_atoms in MOTOR_SERIES
    if name != "series12"
)

GEOMETRY_CIRCUMFERENCE_CASES = (
    pytest.param(Clustering.NONE, Generic.FULL, False, id="none-full"),
    pytest.param(Clustering.NONE, Generic.MONOMIAL, False, id="none-monomial"),
    pytest.param(Clustering.FULL, Generic.FULL, False, id="full-full"),
    pytest.param(Clustering.FULL, Generic.MONOMIAL, False, id="full-monomial"),
    pytest.param(Clustering.FULL, Generic.MONOMIAL, True, id="full-monomial-assume-u1"),
)

MTP2_CASES = (
    pytest.param(3, 36, id="k=3"),
    pytest.param(4, 160, id="k=4"),
)

MTP3_CASES = (
    pytest.param(2, 20, 48, id="k=2"),
)


def _independent_qe_calls(formula: Formula, another_formula: Formula,
                         another_qe: VirtualSubstitution) -> tuple[Formula | None, Formula | None]:
    """Compute both results without inspecting either instance's assumptions.
    """
    return (qe(formula, generic=Generic.FULL),
            another_qe(another_formula, generic=Generic.FULL))


def _qe_error(formula: Formula, **options: Any) -> Exception | None:
    """Return an expected QE error so the benchmark can record its duration.
    """
    try:
        qe(formula, **options)
    except (NoTraceException, ValueError) as error:
        return error
    return None


@pytest.fixture
def geometry_scope() -> Iterator[None]:
    """Keep each geometry case's variables isolated from the other benchmarks.
    """
    VV.push()
    try:
        yield
    finally:
        VV.pop()


@pytest.mark.benchmark(group="qe-source")
def test_assumption_on_bound_variable(benchmark: BenchmarkFixture) -> None:
    """Benchmark rejection of an assumption on a bound variable.
    """
    formula = Ex(x, And(a > 0, x > 9, b == 0))
    assumptions = {x < 8, a > 1}

    error = benchmark.pedantic(_qe_error, args=(formula,), kwargs={"assume": assumptions},
                               rounds=1, iterations=1, warmup_rounds=0)

    assert isinstance(error, ValueError)
    assert re.search('invalid assumption on bound variables in x - 8 < 0', str(error))


@pytest.mark.benchmark(group="qe-source")
def test_assumptions_on_free_variables(benchmark: BenchmarkFixture) -> None:
    """Benchmark QE under assumptions on free variables.
    """
    formula = Ex(y, And(a > 0, y > 9, b == 0))
    assumptions = {x < 8, a > 1}
    expected = b == 0

    result = benchmark.pedantic(qe, args=(formula,), kwargs={"assume": assumptions},
                                rounds=1, iterations=1, warmup_rounds=0)

    assert result == expected


@pytest.mark.benchmark(group="qe-source")
@pytest.mark.parametrize(("formula", "clustering", "expected"), BASIC_QE_CASES)
def test_basic_qe(benchmark: BenchmarkFixture, formula: Formula, clustering: Clustering,
                  expected: Formula) -> None:
    """Benchmark the basic QE examples with their exact expected results.
    """
    result = benchmark.pedantic(qe, args=(formula,), kwargs={"clustering": clustering},
                                rounds=1, iterations=1, warmup_rounds=0)

    assert result == expected


@pytest.mark.benchmark(group="qe-source")
@pytest.mark.parametrize("clustering", CLUSTERING_CHOICES)
def test_davenport_heintz(benchmark: BenchmarkFixture, clustering: Clustering) -> None:
    """Benchmark the Davenport--Heintz example and verify its exact result.
    """
    formula = Ex(c, All((b, a), Implies(Or(And(a == d, b == c), And(a == c, b == 1)),
                                       a**2 == b)))
    expected = And(d != 0, Or(d - 1 == 0, d + 1 == 0))

    result = benchmark.pedantic(qe, args=(formula,), kwargs={"clustering": clustering},
                                rounds=1, iterations=1, warmup_rounds=0)

    assert result == expected


@pytest.mark.benchmark(group="qe-source")
@pytest.mark.parametrize(("clustering", "expected_atoms"), FIVE_GENERIC_CASES)
def test_five_generic_quadratics(benchmark: BenchmarkFixture, clustering: Clustering,
                                 expected_atoms: int) -> None:
    """Benchmark five generic quadratics and verify the known result size.
    """
    result = benchmark.pedantic(qe, args=(five_generic,), kwargs={"clustering": clustering},
                                rounds=1, iterations=1, warmup_rounds=0)

    assert result is not None
    assert sum(1 for _ in result.atoms()) == expected_atoms


@pytest.mark.benchmark(group="qe-geometry")
@pytest.mark.usefixtures("geometry_scope")
def test_geometry_chou_2_1(benchmark: BenchmarkFixture) -> None:
    """Benchmark Chou 2.1 and verify the exact result and assumptions.
    """
    cache_clear()
    formula, expected, _, expected_assumptions = chou_2_1_case()

    result = benchmark.pedantic(
        qe, args=(formula,), kwargs={"clustering": Clustering.FULL, "generic": Generic.MONOMIAL},
        rounds=1, iterations=1, warmup_rounds=0)

    assert result == expected
    assert qe.assumptions == expected_assumptions


@pytest.mark.benchmark(group="qe-geometry")
@pytest.mark.usefixtures("geometry_scope")
@pytest.mark.parametrize(("clustering", "generic", "assume_nonzero"), GEOMETRY_CIRCUMFERENCE_CASES)
def test_geometry_circumference(benchmark: BenchmarkFixture, clustering: Clustering,
                                generic: Generic, assume_nonzero: bool) -> None:
    """Benchmark the circumference theorem and verify its generic assumptions.
    """
    formula, expected, assumptions, expected_assumptions = circumference_case(
        clustering, generic, assume_nonzero)

    result = benchmark.pedantic(
        qe, args=(formula,),
        kwargs={"assume": assumptions, "clustering": clustering, "generic": generic},
        rounds=1, iterations=1, warmup_rounds=0)

    assert result == expected
    assert qe.assumptions == expected_assumptions


@pytest.mark.benchmark(group="qe-source")
def test_hong_failure(benchmark: BenchmarkFixture) -> None:
    """Benchmark Hong's example and verify its expected failure.
    """
    formula = All(x, Ex(y, And(x**2 + x * y + b > 0, x + a * y**2 + b <= 0)))

    error = benchmark.pedantic(_qe_error, args=(formula,), rounds=1, iterations=1,
                               warmup_rounds=0)

    assert isinstance(error, NoTraceException)
    assert re.search('Failed - 1 failure nodes', str(error))


@pytest.mark.benchmark(group="qe-source")
def test_hong_inner_quantifier(benchmark: BenchmarkFixture) -> None:
    """Benchmark Hong's inner quantifier and verify the exact result.
    """
    polynomial = a * x**4 + 2 * a * b * x**2 + a * b**2 + b * x**2 + x**3
    scaled_polynomial = (a**2 * x**4 + 2 * a**2 * b * x**2 + a**2 * b**2
                        + a * b * x**2 + a * x**3)
    formula = Ex(y, And(x**2 + x * y + b > 0, x + a * y**2 + b <= 0))
    expected = Or(
        And(x > 0,
            Or(polynomial < 0,
               And(polynomial == 0,
                   Or(a * x**3 + a * b * x > 0,
                      And(a <= 0, Or(a == 0, x**2 + b == 0)))))),
        And(a != 0, a * b + a * x <= 0,
            Or(x**2 + b > 0, scaled_polynomial < 0),
            Or(a * x < 0, scaled_polynomial > 0)),
        And(Or(x < 0, And(x == 0, b > 0)),
            Or(a < 0, And(b + x <= 0, a == 0))))

    result = benchmark.pedantic(qe, args=(formula,), rounds=1, iterations=1, warmup_rounds=0)

    assert result == expected


@pytest.mark.benchmark(group="qe-source")
def test_independent_virtual_substitution_instances(benchmark: BenchmarkFixture) -> None:
    """Benchmark two QE instances and verify their independent assumptions.
    """
    another_qe = VirtualSubstitution()
    formula = Ex(x, (a + 1) * x**2 + b * x + c == 0)
    another_formula = Ex(x, a * x + b == 0)
    expected = 4 * a * c - b**2 + 4 * c <= 0
    expected_assumptions = [a + 1 != 0]
    another_expected_assumptions = [a != 0]

    result, another_result = benchmark.pedantic(
        _independent_qe_calls, args=(formula, another_formula, another_qe),
        rounds=1, iterations=1, warmup_rounds=0)

    assert result == expected
    assert another_result is T
    assert qe.assumptions == expected_assumptions
    assert another_qe.assumptions == another_expected_assumptions


@pytest.mark.benchmark(group="qe-source")
@pytest.mark.parametrize("clustering", CLUSTERING_CHOICES)
def test_kahan_traditional_guards_fail(benchmark: BenchmarkFixture,
                                      clustering: Clustering) -> None:
    """Benchmark Kahan's example with its expected traditional-guards failure.
    """
    error = benchmark.pedantic(_qe_error, args=(ellipse,), kwargs={"clustering": clustering},
                               rounds=1, iterations=1, warmup_rounds=0)

    assert isinstance(error, NoTraceException)
    assert re.search('Failed - 2 failure nodes', str(error))


@pytest.mark.benchmark(group="qe-source")
@pytest.mark.parametrize(("clustering", "expected_atoms"), KAHAN_CASES)
def test_kahan_without_traditional_guards(benchmark: BenchmarkFixture, clustering: Clustering,
                                         expected_atoms: int) -> None:
    """Benchmark Kahan's example without traditional guards and check its size.
    """
    result = benchmark.pedantic(
        qe, args=(ellipse,), kwargs={"clustering": clustering, "traditional_guards": False},
        rounds=1, iterations=1, warmup_rounds=0)

    assert result is not None
    assert sum(1 for _ in result.atoms()) == expected_atoms


@pytest.mark.benchmark(group="qe-source")
@pytest.mark.parametrize(("clustering", "expected"), MOTZKIN_CASES)
def test_motzkin(benchmark: BenchmarkFixture, clustering: Clustering, expected: Formula) -> None:
    """Benchmark Motzkin's polynomial and verify the exact result.
    """
    result = benchmark.pedantic(qe, args=(motzkin,), kwargs={"clustering": clustering},
                                rounds=1, iterations=1, warmup_rounds=0)

    assert result == expected


@pytest.mark.benchmark(group="qe-source")
@pytest.mark.parametrize("clustering", CLUSTERING_CHOICES)
def test_motzkin_closed(benchmark: BenchmarkFixture, clustering: Clustering) -> None:
    """Benchmark the universally closed Motzkin formula.
    """
    formula = motzkin.all()

    result = benchmark.pedantic(qe, args=(formula,), kwargs={"clustering": clustering},
                                rounds=1, iterations=1, warmup_rounds=0)

    assert result is T


@pytest.mark.benchmark(group="qe-mtp2")
@pytest.mark.parametrize(("k", "expected_output_atoms"), MTP2_CASES)
def test_qe_mtp2(benchmark: BenchmarkFixture, k: int, expected_output_atoms: int) -> None:
    """Benchmark MTP-2 QE and verify the known output size.
    """
    formula = mtp2(k=k)

    result = benchmark.pedantic(qe, args=(formula,), rounds=1, iterations=1,
                                warmup_rounds=0)

    assert result is not None
    assert sum(1 for _ in result.atoms()) == expected_output_atoms


@pytest.mark.benchmark(group="qe-mtp3")
@pytest.mark.parametrize(("k", "expected_input_atoms", "expected_output_atoms"), MTP3_CASES)
def test_qe_mtp3(benchmark: BenchmarkFixture, k: int, expected_input_atoms: int,
                 expected_output_atoms: int) -> None:
    """Benchmark MTP-3 QE and verify the known input and output sizes.
    """
    formula = mtp3(k=k)
    assert sum(1 for _ in formula.atoms()) == expected_input_atoms

    result = benchmark.pedantic(qe, args=(formula,), rounds=1, iterations=1,
                                warmup_rounds=0)

    assert result is not None
    assert not list(result.qvars())
    assert sum(1 for _ in result.atoms()) == expected_output_atoms


@pytest.mark.benchmark(group="qe-period9")
def test_qe_period9(benchmark: BenchmarkFixture) -> None:
    """Benchmark period-9 QE with workers=0 and verify its result.
    """
    assert sum(1 for _ in PERIOD9_INPUT.atoms()) == PERIOD9_INPUT_ATOMS

    result = benchmark.pedantic(qe, args=(PERIOD9_INPUT,), kwargs={"workers": 0},
                                rounds=1, iterations=1, warmup_rounds=0)

    assert result is T


@pytest.mark.benchmark(group="simplify-motor")
@pytest.mark.parametrize(("formula", "expected_input_atoms", "expected_output_atoms"), CASES)
def test_simplify_motor(benchmark: BenchmarkFixture, formula: Formula,
                        expected_input_atoms: int, expected_output_atoms: int) -> None:
    """Benchmark default simplification and verify input and output sizes.
    """
    assert sum(1 for _ in formula.atoms()) == expected_input_atoms

    result = benchmark.pedantic(simplify, args=(formula,), rounds=1, iterations=1,
                                warmup_rounds=0)

    assert sum(1 for _ in result.atoms()) == expected_output_atoms
