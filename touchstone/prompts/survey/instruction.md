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
- A job is something a user of the system would ask for, in the user's own words, with an
  outcome that can be checked exactly in the system's records. A job is not a tool name, an
  endpoint, or a step. Every job takes several different operations (at least three that
  change or decide something, on more than one kind of record) and turns on at least one
  rule. Example: a traveler wants a two-person trip moved to the next day in the same cabin
  with one bag added, paying with a certificate; the rules do not accept a certificate for
  a change, so the card on file must pay, and the bag is free at this traveler's status.
  In a system that is code and files (infrastructure, a database server, a network, a
  simulation, a library), a job is the ticket an engineer gets: a symptom to diagnose and
  fix, a capability to add, a target to meet. Its outcome is checked by inspecting or
  running the system, exactly or, for numeric results, within a tolerance the problem
  itself fixes. In a numerical code the tickets worth writing are physical ones: a
  boundary condition of the wrong type, sign or tag; a unit or scaling error; a time
  step past the stability limit; a discretisation that stopped conserving mass or
  energy; a scheme that lost its order of accuracy; a mesh-quality or single-precision
  problem; an integrator or thermostat that drifts. Their outcome is a conserved
  quantity, an observed convergence order or an error against a reference solution,
  and for a chaotic system a statistic or invariant, never a trajectory.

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
  different part of the system. Each description gives the situation, what the user wants,
  and the rule that decides the outcome; it is for the task's author and may say what the
  student has to find out. The request is all the student will be told about the job:
  the goal or the symptom as the user would write it in a ticket, without the rule, the
  cause, or anything else the student can find in the system. Evidence says where the
  student finds the rest (the error the system returns, a field, a status, a document).
  A capable agent completes a checklist every time, so a job whose rule has to be spelled
  out for the student is the weakest kind: prefer rules the system enforces or shows,
  and causes the student must diagnose. At most a quarter of the jobs may turn on a rule
  the student can only be told, and those come last. Requirements for every job:
  - It can be done through the interface with the student's access, and every fact its
    outcome depends on can be read or observed there or can be told to the student.
  - It has one correct end state, the same for every correct way of doing it.
  Mix the jobs like this, and label each with its kind:
  - incident, at least a third wherever the system's state can go wrong: the user reports
    what they see (totals that do not add up, an operation the system refuses, a process
    that stopped, a report that disagrees with the records) and wants it put right. The
    cause is in the records or the configuration and is not stated: a half-finished
    import, a job that ran twice, a manual edit, a setting changed, each a state the
    system could really reach. The strongest have two or three independent causes behind
    one symptom, spread over enough records that the student must query and reason, not
    read one record. The outcome is the repaired state, with everything sound left alone.
  - read-then-decide, about a third: the user states a goal and the right action depends
    on data the student must read first (which batch expires first, which orders a change
    affects, which counts disagree, which log line shows the cause). Ask the way a real
    ticket does, without naming the records or the cause, as long as the system shows them.
  - partly-forbidden, about a quarter: a rule forbids part of what the user asks while the
    rest is allowed (three lines to ship, one of which may not ship), so the correct
    outcome is a specific change plus a refusal the student records through the interface
    (a note or a status the system offers), and never "nothing happened".
  - act: the rest.
  At least three jobs take fifteen or more operations. At most two jobs turn on the same
  rule, and no two share both their rule and their kind of record.
  Leave out the service's own control, session, diagnostic, or configuration operations
  (starting a conversation, reporting runtime status, ending a session); those are plumbing,
  not jobs. Vary the situations: different customers, different states of the data,
  different rules. Order the jobs from most to least demanding, where demanding means
  how much the student must find out and decide before acting, then how many operations:
  when fewer tasks are written than jobs listed, the first ones are used.

Write nothing else into /app/out.
