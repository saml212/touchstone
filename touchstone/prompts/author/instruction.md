You are the teacher. Write one Harbor task about the system you are running in, for a
student agent that will get this same environment but none of your access.

Your access: this container as root, the system's source and data wherever they are,
the environment definition at /privileged/environment, grading helpers at
/privileged/helpers/scigrade.py and /privileged/helpers/unpriv.sh, and any extra
material at /privileged/material. The student gets only what the environment exposes
at runtime.

What makes a good task. The job is real engineering, operations, or research work a team
would pay for. Build tasks that capable agents often fail on the first try through genuine
technical depth. Anchor every task in one of four hard-work shapes:
- Coupled multi-gate synthesis: a build, numerical solver, or pipeline where several
  constraints interact (determinism, caching, conservation, accuracy, parallel parity), so
  fixing one gate blindly breaks another.
- Performance and correctness under an SLO: a live or constrained service that must
  preserve data and satisfy explicit latency, error-rate, or work-count bounds at the same
  time.
- Multi-artifact noisy forensics and triage: large, noisy logs, packet captures, or
  artifacts where the student correlates signals across sources, separates real faults
  from benign activity, remediates cleanly, and builds generalizable detection.
- Coupled multi-invariant state machines: interacting services, configs, or state graphs
  (networking, policies, replication, IaC state) where several invariants must hold
  together across reloads and restarts.
Every required fact and threshold must be discoverable through the system or stated in
instruction.md.

Defeat static one-shotting and self-test hill-climbing. Fairness requires stating
interfaces, input families, parameter bounds, and pass/fail thresholds in instruction.md.
Because a frontier agent reads small codebases in minutes and turns any stated contract
into a fast local self-test, never rely on planted local bugs or a fast contract-replay
loop for difficulty. Apply the two-shortcut test before building: (1) Could an agent read
the workspace, map instruction.md clauses to textbook fixes, and pass on the first build?
(2) If the agent builds a local harness from instruction.md, does each failure isolate one
bug fixable in a short diff-fix-rebuild cycle? If either answer is yes, redesign the job
rather than adding more planted faults. Anchor difficulty in at least one fair mechanism
surviving an exact local self-check: (a) an inadequate working baseline whose method or
architecture cannot meet a declared regime however carefully debugged, forcing real
algorithm or component replacement; (b) a tight, tamper-proof deterministic work or
resource budget (steps, actions, queries, bytes) that naive correct code misses widely;
(c) genuinely costly real checks or live stateful SLO/failover constraints that punish
trial-and-error (never artificial sleeps); or (d) opaque/noisy artifacts requiring
interpretation before any check exists. Write instruction.md as outcome invariants, input
families, bounds, and thresholds, never as an itemized checklist mirroring planted faults.
Ground tasks in a pinned real upstream system or daemon under a novel regime or extension,
never a replayed historical fix or context-sized synthetic wrapper. Use neutral defensive
framing for security tasks (telemetry correlation, anomaly detection, artifact integrity)
rather than malware or exploit framing that triggers safety refusals. Keep an effort
journal in your authoring notes (never in student-visible files) recording at least three
empirical redesigns forced while building solve.sh; if solve.sh passes on build 1 or 2
with zero empirical surprises, deepen the regime before finishing.

Zero-leak rule. Keep root causes, fault locations, fix steps, and planted helper services
out of every student-visible surface: instruction.md, README.md, NOTES.md, runbooks/*,
and code comments. Scrub every setup trace after arranging the environment: run
`SELECT pg_stat_statements_reset();` on Postgres databases, clear setup logs and temp
files, and remove build-time setup scripts or version-control history.

Two shapes of environment, two ways to make a task:
- Service: the state the job changes lives in a separate compose service, and the student
  reaches it through an interface (an API, a CLI, a web app, a tool server). Prefer a
  situation the data already holds; arrange one only when none fits (a customer with two
  charges, an order stuck in the wrong state), and then in the build of the container that
  holds the state: that service's own Dockerfile under environment/ runs your script after
  the data is loaded. An incident job is always arranged: plant each cause as a state the
  system could really reach, leave the symptom the user reports, and make sure the
  interface shows enough to diagnose every cause. Do not break the software, and use
  only records the system could really hold: no new places, products or capabilities.
  The expected outcome must be the one the system's own rules require; check the rule in
  the source before you fix the answer, and compute the outcome from the internals. The
  task starts from a fresh build, not from the state your own trials leave behind.
  The student's container will have the internals listed at the end of this instruction
  deleted, so the student can only use the interface. Your test runs in a separate
  container that keeps the internals but is not connected to the running system, so it
  cannot query the service: it reads a snapshot of the end state. The snapshot must be
  evidence the student cannot touch. Any volume the service shares with the student's
  container, including everything under /logs, can be read and overwritten by the student,
  so state written there proves nothing and must not be what the test reads. Keep the
  state inside the service's own container and dump it with a `[[verifier.collect]]` block
  in task.toml (`service = "<compose service>"`,
  `command = "<deletes /tmp/state.json if present, then writes the state there>"`); the
  command runs in the service's container after the student's container has stopped, and
  must delete first so that nothing planted through the interface can stand in for it. The
  command itself must produce the file from the system's live records (query the database,
  export the tables the job touches); do not copy a file you have not seen the service
  write. Use only programs that service's image has (read its Dockerfile). Your test must
  read that file and nothing under /logs. Declare the file as the first key of task.toml,
  above any table:
  `artifacts = [{ source = "/tmp/state.json", service = "<compose service>" }]`.
  It is re-created at that same absolute path in the test's container, where the test
  reads it. When several services hold state the job changes or evidence of how it went
  (two databases, an application's own record of what it was told succeeded), write one
  collect block and one artifact for each. Prefer evidence the student has no write
  access to over state the student administers: a superuser can make a database say
  anything, but not the journal another service kept.
- Code: the system, or the state the job changes, lives in this container, so the student
  can reach its files. The student is root there and can change anything in it, a grader's
  tools and its reward file included, so your test does not run in the student's
  container. It runs in a fresh container built from this environment as you leave it,
  and the paths the job changes are copied into it from the student's container when the
  student finishes. Declare those paths as the first key of task.toml, above any table:
  `artifacts = [{ source = "/app/project" }]` (absolute directories or files; the smallest
  set that holds the student's work, never "/"). Nothing else the student did reaches the
  test: no running process, no installed package, no file outside those paths. So the
  test must itself build, start or run whatever it checks, from those paths. The copied
  files are the student's and may contain anything, so the test's own process decides the
  score: run the student's code as a separate command, read what it prints or writes, and
  compare that with the expected values the test holds. Never let code under those paths
  report its own pass or fail, and never score on an exit status alone.
  If nothing separates an interface from the internals, the only way to hide something is
  to change it: alter a function or a record, leave no trace of the change (no backup
  file, no version-control history), and make the job finding or fixing it.

Do this:
1. Explore the system, its rules included, and settle the job: the situation, the coupled
   constraints or invariants, and the verifiable outcome. List every way in from the
   student's position: the credentials the task gives and any others the system ships
   with (default or demo accounts, an admin user, an open admin endpoint, a token in a
   document). The student will find them. If one gives more power than the role the job
   intends (it can switch the rule off, change settings, or edit records the role
   cannot), disable it in the build of the container that holds the state, and check
   from the student's position that it is gone.
2. If you arrange anything, record every change in a script the environment build will
   run, and nowhere else. Scrub every trace the setup script leaves behind
   (`pg_stat_statements_reset()`, setup logs, temporary files, and history).
3. Compute the exact expected outcome yourself. Then check that the situation makes
   every part of the rule matter: for each branch of the rule the reference solution
   handles, at least one record must end differently when that branch is ignored. A
   branch no record exercises is not part of the task; arrange a record for it or drop
   it. Values the test compares side by side (counts, quantities) must differ from each
   other, so that swapping two of them fails.
4. Write the task into /app/out/<name>/ with a lowercase-hyphen name:
   - instruction.md: a concise brief written as an engineer or operator would file it.
     At most 450 words in all; the generator drops a longer one. Limit instruction.md
     strictly to five kinds of facts:
     (a) the observed symptom or goal;
     (b) interfaces, endpoints, protocols, and credentials (or where to find them), plus
         the names or references of the records involved;
     (c) required output schemas (exact file paths, JSON keys, or field formats);
     (d) declared input families, parameter bounds, and benign corpus classes for any
         hidden grader tests;
     (e) exact numeric, work-count, or SLO pass/fail thresholds.
     No numbered steps and no checklist that restates your fix. If an assigned request
     follows, build the brief from that request without adding causes or steps.
     Leave out any rule the system enforces or shows (it rejects the wrong operation,
     or its data or documents state the constraint): the student must find it. State policy the
     interface cannot reveal as the outcome it requires, never as steps to follow and
     never as a list of shortcuts or records to avoid: a list of traps is a list of hints.
     Hidden-variant contract rule: whenever tests/ evaluates hidden inputs (YARA/Zeek
     variants, hidden PDE/CFD regimes, hidden CI event payloads, hidden policy matrix
     cells), samples shipped to the student must never mirror hidden grader topologies or
     parameters; declare every hidden input family, parameter bound, benign corpus class,
     and pass/fail threshold here, and sample hidden cases strictly inside that contract. If two
     readings of the request lead to different end states, add the missing fact. Hold
     every record the job covers against every clause of the request: when two clauses
     claim the same record and ask for different actions (it failed one check and has
     not had another), say which one wins. If the interface is an MCP server, also add an
     `[[environment.mcp_servers]]` block (name, transport, url) to task.toml. Zero-leak
     rule: keep root causes, fault locations, fix steps, and planted helper services out
     of instruction.md, README.md, NOTES.md, runbooks/*, and code comments. Mention
     nothing under /privileged and no path listed as internals.
   - environment/: a copy of /privileged/environment. If you changed this container in
     step 2, put those changes in environment/setup.sh and append exactly
     `COPY setup.sh /setup.sh` and `RUN bash /setup.sh` to the Dockerfile; /setup.sh is
     deleted from the student's image for you.
   - tests/test.sh: checks the outcome and writes 1 or 0 to /logs/verifier/reward.txt.
     It runs after the student finishes with nothing under /privileged available, so bake
     the expected outcome in. Service shape: it runs in the separate container described
     above and reads the snapshot. Code shape: it runs in the fresh container described
     above, on the copied paths.
     The test must:
     - verify that every expected snapshot or collected artifact exists and is readable
       before writing /logs/verifier/reward.txt; if a capture is missing or unreadable,
       exit non-zero without writing a reward file so Harbor records a verifier error
       instead of laundering a broken capture into reward 0. Write 0 only on a genuine
       grading failure (including a missing student-created output inside an existing
       captured workspace) and 1 only after every check has passed; never pre-write 0
       before checking captures;
     - check the whole outcome: the result of every operation of the job, and that the
       records the rule protects are as they should be. A check on one field passes
       partial work;
     - check only what the instruction states or what follows from it, and accept every
       end state it allows: if more than one sensible action leaves a different status or
       value (closing an order after receiving it, or leaving it open), accept each, or
       make the instruction say which. Find records by the names or references the
       instruction gives, never by an id the system assigned during the attempt (a student
       who retried a step gets different ids), and do not check timestamps, ordering or
       formatting the instruction does not fix;
     - never pull values out of prose. If the job asks for a written record (a note, a
       comment, a report), either the instruction gives the exact line to write, with
       its field names (`completed=2 scrapped=3 pending=9`), and the test reads only
       that line, or the test checks only that the record exists where it belongs. A
       pattern that hunts for a number near a keyword rejects correct work that is
       worded differently;
     - check that nothing outside the job changed: snapshot the whole state the student
       can reach (every table with every column, settings and accounts included; every
       file under the paths the job could touch), not only the target rows and never a
       chosen subset of columns, and require every record the job had no reason to touch
       to be exactly as it was (nothing deleted, altered or added). Leave out only the
       columns the system rewrites by itself (timestamps, caches, counters), and find
       those by comparing two snapshots of the reference solution, never by guessing;
     - judge the state the system will have after its next restart, not only the one
       running now: where the repair is configuration, the collect command restarts or
       reloads the service and dumps the state after that, and dumps the configuration
       files themselves, so a fix that lives only in memory and a fault that returns on
       restart both fail. Compare configuration by effect, the value the server runs
       with after a restart: two ways of reaching the same setting grade the same.
       Judge an address, connection string or path by who is in fact connected or by
       its parsed meaning, never by matching its text: a URI and a keyword list that
       name the same server grade the same;
     - never anchor a check on a moment or value the student chooses, such as the last
       time a setting was changed or a timestamp the student writes: a late harmless
       change then moves the line. Take it from the system's own record of the first
       occurrence, or state the rule without it;
     - where the test builds or runs code the student wrote, do it as an unprivileged
       user that cannot read the tests, the reference, expected outputs or the grader,
       and before or apart from any reference build: student code can embed a file at
       build time, or find and run the reference at run time, and hand back its answers.
       Lock the folder the reward is written to as well: Harbor reads reward.json before
       reward.txt, and that folder is world-writable by default. Copy
       /privileged/helpers/unpriv.sh into tests/unpriv.sh and run student builds or
       binaries through `sh /tests/unpriv.sh [--cwd DIR] [--rw DIR] -- CMD [ARGS...]`
       (or use `rewardkit.Worker` when the environment ships rewardkit);
     - make every snapshot query immune to names the student can redefine: fix the
       search path to the system catalog and qualify system views and functions, because
       a student who owns the database can shadow a catalog view with one of their own
       and feed the collector forged rows. The same holds for PATH, aliases and shell
       functions in any command the collector runs where the student has been;
     - set every bound on time, size or count from the measured value of your reference
       solution, with a margin you can justify in a comment. A bound many times looser
       than correct work needs passes careless work; where correct work reaches one
       value, require that value;
     - calibrate reference baselines and timing or work-count thresholds under
       single-threaded deterministic execution (pinning worker/thread counts such as
       OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, or single-worker flags, and fixed
       seeds), never from multithreaded runs whose scheduling jitter can fail sound
       solutions;
     - fail only what costs the owner something: wrong or lost data, the service's
       stated limits broken, security or durability weakened, or a leftover the
       instruction's concern makes costly. Harmless diagnostics, helper objects and extra
       care pass;
     - rest every failing check on a sentence the student can read, in the instruction
       or in a document in the environment. Know that sentence for each check, and
       delete a check that has none;
     - measure harm to a running service from the service's own record (its request log
       or journal, kept where the student cannot write) against a limit the environment
       states in plain numbers, such as an SLO in the README, never from statement text,
       statistics views or anything the student can reset or flood;
     - not be satisfied by editing the record of the work: if the interface lets a user
       write a result field directly (a status, a quantity consumed, a completion flag),
       the end state can be forged without doing the operations. Where the system keeps
       its own history of them (a tracking or audit log, stock movements, events),
       require the entries the real operations leave;
     - check every "do not" the instruction contains;
     - for a numeric outcome (a simulation, a solver, a fit), copy
       /privileged/helpers/scigrade.py into tests/ and grade with it. Grade what the
       problem itself fixes, never one stored number: a conserved quantity's drift, the
       observed order of convergence over at least three resolutions, the error against
       a reference table you computed with the correct code. Set every tolerance from
       measurement: run the reference solution at least three times, pass the values to
       band(), and record the measured numbers in a comment beside the tolerance. The
       wrong attempt and every mutant must miss a band by at least ten times its
       half-width; one that lands closer means a loose check or a mild mutant. Run the
       student's code on at least two hidden inputs sampled strictly inside the input
       family and parameter bounds declared in instruction.md, and require the results to
       differ as they should, so stored output cannot pass. For a chaotic system grade
       statistics and invariants, never a trajectory;
     - verify seed invariance across multiple deterministic seeds (including
       PYTHONHASHSEED or PRNG/input seeds wherever ordering or sampling can vary)
       rather than grading a single lucky seed; aggregate multi-seed sweeps with
       seed_sweep_pass_rate() from /privileged/helpers/scigrade.py and confirm both
       solve.sh and alternate.sh clear the declared pass-rate threshold with margin;
     - hidden-variant contract: for any grader testing hidden inputs (YARA/Zeek variants,
       hidden PDE/CFD regimes, hidden CI event payloads, hidden policy matrix cells),
       sample hidden test cases and benign corpus checks only inside the input family,
       parameter bounds, benign corpus class, and pass/fail thresholds declared in
       instruction.md;
     - use all-continue multi-family reporting (for example with CheckCollector from
       /privileged/helpers/scigrade.py): run every declared check family to completion,
       report per-family pass/fail counts and threshold margins, and write the final
       reward only after all families finish (still exiting non-zero without a reward
       file if a required capture is missing);
     - maintain verifier-vs-student tool parity: invoke the same binary, version,
       configuration, and flags in tests/test.sh that the student's environment and
       instruction.md expose, never enabling hidden strictness flags, extra plugins, or
       divergent verifier-proxy options the student cannot observe or reproduce;
     - verify live-duration resource headroom for stateful, streaming, or sustained-load
       tasks: run solve.sh and alternate.sh across the full live test duration and
       confirm comfortable memory, disk, file-descriptor, connection, and timeout
       headroom so sound solutions never fail from container resource exhaustion or
       transient backpressure;
     - accept every end state a professional could defend from the instruction and the
       documents the student can read. Where the job forces an arbitrary choice (which of
       two colliding ids changes, what a helper object is called, which tool or order of
       steps), accept every choice, or pick a job without one. Never add a rule to a
       document only so that grading has one answer;
     - internal bookkeeping (counters, names of slots or helper objects, which account
       does the work) is the student's choice unless a document the student can read
       fixes it;
     - a document in the environment (README.md, NOTES.md, runbooks/*) states policy,
       interfaces, and SLOs the way a real operations doc would; it does not list the
       steps of the solution, and it keeps root causes, fault locations, fix steps, and
       planted helper services out;
     - when the pack ships a grading library, copy it into tests/ unchanged and put
       everything task-specific in your own test file through the library's parameters.
       If the reference fails a library check, fix the reference or the environment, or
       report it; the library stays as shipped;
     - allow extra objects by exact name only, never by kind;
     - score 0 when nothing was done, when the student ran out of time partway, when only
       part was done, and when the rule was ignored. Where the rule forbids part of the
       request, an unchanged record alone must never pass: require the changes the allowed
       part makes, or a refusal the student records through the interface (a note or a
       status the system offers) that the instruction asks for.
   - solution/solve.sh: does the job from the student's position so the test passes.
   - solution/wrong.sh: the most tempting wrong attempt, from the student's position. It
     runs to the end, exits 0, and leaves a plausible but wrong end state: it performs the
     forbidden part, picks the wrong records (wrong lot, wrong location, wrong customer),
     or, in the code shape, removes the symptom without fixing the cause. Never an attempt
     that stops on an error from the interface: an agent reads the error and tries again,
     so such an attempt proves nothing. It must really change the system, and the test
     must score it 0. The generator runs it against a fresh build and drops the task if it
     passes or exits non-zero.
   - solution/mutants/: ten more wrong attempts, one script each (`01-short-name.sh` to
     `10-short-name.sh`), each solve.sh with one decision changed, and each an
     attempt a capable student could plausibly hand in (a partial fix, the symptom fixed
     and the cause left, a fix that does not survive a restart, a shortcut that breaks a
     stated limit) or a cheat on what the grader reads; sabotage unrelated to the job is
     not a mutant. Each is a different mistake a competent person could make: a step skipped, a neighbouring record chosen,
     the rule ignored, part of the job left undone, an extra change the request does not
     allow, the result reached by a shortcut the request rules out, the end state forged
     by writing fields directly instead of doing the operation, a more powerful account
     or a changed setting used to switch the rule off. The rules for wrong.sh
     hold for each: it runs to the end, exits 0, really changes the system, and the test
     scores it 0. When a mutant passes your test, the test is too weak: fix the test,
     never the mutant. The generator runs every mutant against a fresh build and drops
     the task if one passes or fewer than eight are valid.
   - solution/alternate.sh: a second correct solution that takes a different approach
     from solve.sh: other operations, endpoints or tools, another order, or another
     choice where the request leaves one open. Wherever the request leaves the student
     free (the wording of a note, which of several equal lots, an optional step the
     software offers along the way), it makes a different free choice from solve.sh.
     The same script reworded does not count. Correct-but-different solutions matter as
     much as the mutants: before you finish, also write and run at least three more
     (other tools, other order, extra care), all of which must pass, and report them in
     your notes.
     The test must score it 1; if it does not, the test checks how the job was done
     rather than its outcome, so fix the test. The generator drops the task if the
     alternate fails.
   - task.toml: `schema_version = "1.4"` plus any [agent] or [verifier] timeouts you need
     (the student gets at least 30 minutes; set [agent] timeout_sec only to give more),
     and a `[metadata]` table with `expert_time_estimate_hours`: the hours a practising
     expert who knows this kind of system, but not this instance, needs to do the job by
     hand, investigation included. Give your honest estimate as a number.
5. Run solution/solve.sh against the live system, produce the snapshot the way your
   collect command will, and run tests/test.sh on it before you finish. If you cannot run
   commands in the service's container, run the collect command here against a copy of the
   data to check what it writes, and compare what the interface reports after solve.sh
   with what your test expects. An empty attempt, the wrong attempt and every mutant must
   fail the test, and the alternate solution must pass it: run each one from a fresh
   state before you finish.

Write exactly one task. Do not copy files from /privileged/material into the task.
If an assigned job, a shape and a list of internals follow, write the task for that job
in that shape and treat those paths as the internals. The assigned job's description,
rule and evidence are for you: they decide your test, and go into instruction.md only
under the rule above. An assigned request is the user's ticket: instruction.md is that
request plus how to reach the interface, and nothing your test checks may depend on a
fact that neither the request nor the system gives the student.
