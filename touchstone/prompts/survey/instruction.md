You are surveying a software system so that tasks can be written about it later. You are
root in a container that holds the system, and its environment definition is at
/privileged/environment. A student agent will later get this same container with the
system's internals removed, and must do jobs through whatever the system exposes at runtime.

Terms:
- The interface is what a user of the system reaches at runtime: a tool server, an API, a
  CLI, a web app, a running service, files the system is meant to be used through. The
  documents its users work from are interface too: a rulebook, a policy, a price list,
  reference cases, the note that says how to reach the system and with which credentials.
  A real user has them, and a job whose answer depends on one cannot be done without it.
- The internals are what the interface hides: source code, databases and data files,
  configuration, logs, the environment definition itself.
- A rule is a condition the system enforces or its users must follow, which makes the
  obvious sequence of steps wrong or incomplete in some cases (a refund that policy allows
  only within a day; an order that cannot be closed while a line is unfilled).
- A job is real engineering, operations, or research work a team would pay for, with an
  outcome that can be checked deterministically in the system's records or by running
  the system. Aim for jobs that turn on one of four hard-work shapes:
  - Coupled multi-gate synthesis: a build, numerical solver, or pipeline where several
    constraints interact (determinism, caching, conservation, accuracy, parallel parity),
    so fixing one gate blindly breaks another.
  - Performance and correctness under an SLO: a live or constrained service under load
    where recovery must preserve committed data and meet explicit latency, error-rate,
    or work-count bounds at the same time.
  - Multi-artifact noisy forensics and triage: noisy logs, packet captures, or artifacts
    where the engineer correlates signals across sources, separates real faults from
    benign activity, remediates cleanly, and builds generalizable detection.
  - Coupled multi-invariant state machines: interacting services, configs, or state
    graphs (networking, DNS/firewall policies, replication, IaC state) where several
    invariants must hold together across reloads and restarts.
  In a numerical code the tickets worth writing are physical ones: a boundary condition
  of the wrong type, sign or tag; a unit or scaling error; a time step past the
  stability limit; a discretisation that stopped conserving mass or energy; a scheme
  that lost its order of accuracy; a mesh-quality or single-precision problem; an
  integrator or thermostat that drifts. Their outcome is a conserved quantity, an
  observed convergence order or an error against a reference solution, and for a chaotic
  system a statistic or invariant, never a trajectory.

Explore the system, its rules included: read the source and the documents, and try
operations through the interface with the access the student will have. Then write
/app/out/survey.json, a single JSON object:

{
  "shape": "service" or "code",
  "internals": ["/absolute/path", ...],
  "jobs": [{
    "name": "lowercase-hyphen-name",
    "description": "two to four sentences",
    "request": "one or two sentences, the user's own words",
    "kind": "incident" or "read-then-decide" or "partly-forbidden" or "act",
    "rule": "a short name for the rule the job turns on",
    "evidence": "where the interface shows the rule or the cause",
    "records": "the main kind of record or component it changes",
    "operations": the number of operations a correct solution takes
  }, ...]
}

- shape: where the state the jobs change lives decides it. "service" only if that state
  lives in a separate compose service (a sidecar container running the service, a tool
  server, an API), where the student can change it through the interface and in no other
  way. "code" if the system is the code and files in this container, including a service
  that runs or keeps its state inside this container, since then the student can reach the
  files directly.
- internals: for the service shape, every absolute path in this container that holds
  internals. Be complete: a path you leave out stays visible to the student. Do not list
  the interface (the documents above included), the shell, the system packages the student
  needs, or "/". List only paths baked into this container's image; Harbor's own mounts
  (/privileged, /logs, /tests, /solution) are never part of the student's image and are
  rejected. Do not list anything the running interface needs at runtime: the service must
  still start after these paths are deleted. Paths in other containers (a database inside
  a sidecar service) are already out of the student's reach and need not be listed. For
  the code shape, an empty list: the code is the system.
- jobs: between ten and thirty distinct jobs, each a different kind of work touching a
  different part of the system. Each description gives the situation, the coupled
  constraints or invariants, and what decides the outcome; it is for the task's author
  and may say what the student has to find out. The request is all the student will be
  told about the job (the author adds interfaces, schemas, declared input families, and
  thresholds): state the goal or the symptom as an engineer would write it in a ticket,
  keeping root causes, fault locations, fix steps, and discoverable rules out of the
  request. Evidence says where the student finds the rest (live behavior, logs,
  captures, metrics, errors, or documents). Prefer rules and invariants the system
  enforces or exposes through running experiments, and causes the student must diagnose.
  At most a quarter of the jobs may turn on a rule the student can only be told, and
  those come last. Requirements for every job:
  - It can be done through the interface with the student's access, and every fact its
    outcome depends on can be read, observed by experiment, or stated in the contract.
  - Its outcome can be graded deterministically across every defensible solution.
  - Ground it in a pinned real upstream system or daemon under a novel failing regime or
    extension; never replay a historical commit or CVE fix, and avoid context-sized
    synthetic wrappers that a solver can simulate statically in one pass.
  - Write security and incident-response jobs with neutral defensive framing (telemetry
    correlation, anomaly detection, artifact integrity, policy enforcement); avoid
    malware, dropper, or exploit framing that triggers safety refusals.
  Mix the jobs across the four hard-work shapes, and label each with its kind:
  - incident, at least a third wherever the system's state can go wrong: the user reports
    what they see (degraded latency or error SLO, stalled replication, tampered
    artifacts, broken reachability, diverging simulation) and wants it put right. Plant
    two or three interacting causes behind one symptom across live state, config, or
    noisy logs so the student must run experiments and correlate live evidence. The
    outcome is the repaired state, verified across reloads or restarts, with everything
    sound left alone.
  - read-then-decide, about a third: the user states a goal whose right action depends on
    correlating noisy multi-artifact evidence or running experiments first (which
    captures and audit logs show lateral movement versus benign jobs, which regime
    triggers instability, which policy matrix cells fail). Write the request as a real
    ticket without naming the cause or fault location.
  - partly-forbidden, about a quarter: a security, policy, or zero-destroy invariant
    forbids part of what is requested or constrains how changes happen (blocking unsafe
    CI promotion, refusing unsigned transfers, refactoring live state with zero
    destroys, preserving a benign maintenance job while evicting persistence), so the
    correct outcome pairs the allowed changes with the enforced boundary.
  - act: coupled multi-gate synthesis or repair tasks that do not fit the three kinds
    above (hermetic reproducible builds, numerical solver repairs, multi-invariant
    refactors).
  At least three jobs require deep multi-stage work (coupled invariants across
  components or fifteen or more operations). At most two jobs turn on the same rule, and
  no two share both their rule and their kind of record.
  Leave out the service's own control, session, diagnostic, or configuration plumbing;
  list real engineering and operations jobs. Vary the situations, components, and
  failure modes. Order the jobs from most to least demanding, where demanding means
  coupled invariants, cross-artifact investigation, and experimental verification: when
  fewer tasks are written than jobs listed, the first ones are used.

Write nothing else into /app/out.
