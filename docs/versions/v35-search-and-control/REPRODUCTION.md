This is a demonstration in a made world, not evidence about people.

# Reproducing the V35 opening

Use the project interpreter from the inner repository in an isolated copy
with empty V35 output and scratch directories. Keep the existing environment
and prior evidence intact. The scientific dependencies are those used by
V33 and V34. The first check calls the installed one-step policy library.
All program entry points are Python modules. The commands below describe
the opening workflow under its original immutable clock. After cutoff use
the retained audits. A new scientific run needs its own approved window.

1. Check the project tests with `-B -m pytest -p no:cacheprovider tests/test_gates.py tests/test_v35.py`.
2. Run `-B -m runners.run_v35 A --phase check`, followed by the pilot and
   verify phases for each letter. The supervisor runs any missing predecessors
   in check, pilot, primary, replay and verify order. The pilot is excluded.
   A is arithmetic only. B and C are independent of one another.
3. Run `-B -m runners.report_v35 all` for the opening tables. The collector
   requires the source, original and replay hashes to agree. Once extended
   tables exist, use `-B -m runners.return_v35` for the combined record.
4. The extension supervisor `-B -m runners.run_v35_extensions --count 2`
   first handles D-return and a timed first layout. The next invocation
   takes at most the number of pending jobs requested, up to 35 for the
   remaining layouts. Each job separately traverses all five phases.
   The [extension register](EXTENSIONS.md) fixes the three noise levels and
   nested horizons. Leads use the ordinary noise and eight steps.
5. The [command selection comparison](SPLIT_PLAN.md) runs through
   `-B -m runners.run_v35_selection` in the same slot. Its timing pass
   is separate from numerical replay. The phase receipts record actual
   numerical pool sizes. Timing differences across runs are expected.
6. The original layout dispatcher stopped at X00-1. Run
   `-B -m runners.diagnose_v35_rate` once on that excluded pilot. Then run
   `-B -m runners.resume_v35_layouts`. It recognizes only the recorded
   unsupported-rate exception and continues independent unfinished layouts.
   Other failures stop dispatch. Do not rerun the original dispatcher after
   the holds have been filed. The 12 lower-noise holds retain their charges
   and receive no substitute result. The other 24 layouts passed all phases.
7. The separately [registered direct search](PERSISTENCE_PLAN.md) uses
   `-B -m runners.run_v35_persistence`. Its empirical rank channel and
   controller memory differ from those of the first comparison.
8. Run `-B -m runners.return_v35` to bind the combined local return. It
   checks all source pins and replay hashes and independently reconstructs
   the hidden-payoff horizon by enumerating stopping times with rational
   arithmetic. It resimulates B from separate code, refits by QR and checks
   all five remapping panels. Use this collector after extension. The first
   collector can only write the original subset. The local charge records
   are required for filing. Check the exported evidence alone with the
   targeted V35 tests in an isolated copy.

Set OMP, OpenBLAS, MKL, NumExpr, Numba and BLIS thread counts to one before
import and disable CUDA. Run checks below normal, serially, when the slot
is free. No background scheduler or accelerator is required.

## Opening exceptions

The prelaunch roster test first expected 22 IDs. Enumerating the packet
gave 24, and the test now compares their names as well as their number.
This correction preceded primary work. X00-1 exposed the rate issue.
The wider temperature search was diagnostic only. It did not relax the
rate requirement. Supplying a new encoder for the direct search left all
earlier results in place. The original D table is retained in its cell
payload. The rendered D report links the subsequent D-return result.

## Recovery and cost

The operating-system lock admits one V35 supervisor at a time. A frozen
worker starts below normal with numerical thread limits set before import.
It sees its own copy of the bound inputs. Completed phase IDs bind their
output and source hashes. Re-entry rechecks those hashes. A changed file,
interrupted attempt or unresolved active worker requires reconciliation.
Preserve the original receipt and its reserved charge during diagnosis.
Never reset the clock, discard an adverse estimate or run a completed
shard again to fill the schedule.

The time ledger starts with 300 CPU-seconds for opening setup, tests and
filing. Each completed pass is charged its measured process time plus two
seconds for supervision. An interrupted pass retains its reservation or
conservative elapsed charge. The machine-local cost records contain
process identities. The opening used 1,178.21 charged CPU-seconds (0.3273
CPU-hours), including all 12 failed pilot attempts and the allowance. The
layout and selection jobs drew from D–F. The diagnostic and the direct
search drew from follow-up time, with replay and verification protected.
The unused ceiling is not a request for repeat runs. The opening uses
less than the 2 GiB local reservation
and creates no persistent bulk trajectories.

## Evidence boundaries

A successful byte replay tests execution. Independent checks include
state enumeration, dynamic programming, policy reconstruction, Gaussian
integration, analytic baselines, crossed block arithmetic, exposure limits
and the physical controls. The learned comparisons use one implementation
plus reconstruction of key quantities. They are not independent full
reimplementations of every learner. A procedural count, a general speed
advantage, a causal interpretation and a claim about people would each
require evidence beyond this opening.

The sender index contains only locally prepared aggregates. A release,
receipt and downstream use are different events. The opening commit is a
base reference. A missing registration commit is explicit while unpublished.
