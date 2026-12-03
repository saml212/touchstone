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

Explore the system, its rules included: read the source and the documents, and try
operations through the interface with the access the student will have. Then write
/app/out/survey.json, a single JSON object:

{
  "shape": "service" or "code",
  "internals": ["/absolute/path", ...],
  "jobs": [{"name": "lowercase-hyphen-name", "description": "two to four sentences"}, ...]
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
  and the rule that decides the outcome, from the user's side. Requirements for every job:
  - It can be done through the interface with the student's access, and every fact its
    outcome depends on can be read or observed there or can be told to the student.
  - It has one correct end state, the same for every correct way of doing it.
  - In about a third of the jobs a rule forbids part of what the user asks while the rest
    is allowed (three lines to ship, one of which may not ship), so the correct outcome is
    a specific change and never "nothing happened".
  Leave out the service's own control, session, diagnostic, or configuration operations
  (starting a conversation, reporting runtime status, ending a session); those are plumbing,
  not jobs. Vary the situations: different customers, different states of the data,
  different rules. Order the jobs from most to least demanding: when fewer tasks are
  written than jobs listed, the first ones are used.

Write nothing else into /app/out.
