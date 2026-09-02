# gator-tools

Tooling bundled with the project in this directory.

Packaging note: installation instructions have been adapted for the bundled copy.

| | |
| --- | --- |
| [`skills/multi-agent-coordination`](skills/multi-agent-coordination/SKILL.md) | Coordinate several coding agents over one repository: joins, presence leases, exclusive file claims, named-reviewer quorums, blocking design questions, handoffs, and commit-pinned merge gates. Local Git backend by default; Redis Streams when agents are on different machines. |
| [`scripts/check-syntax.mjs`](scripts/check-syntax.mjs) | Parse every JavaScript file under the given roots and fail on the first syntax error. A gate, not a linter. |

## Using the coordination skill

The skill resolves its own scripts relative to `SKILL.md`. Run it with the
project repository as the working directory:

```sh
node gator-tools/skills/multi-agent-coordination/scripts/coord.mjs init \
  --backend local --project my-project --base main \
  --integrator maintainer --queue TASKS.md --review-quorum 1
```

Point your agent instructions — `AGENTS.md`, `CLAUDE.md`, or `.claude/` — at
that path so an agent finds it without being told each session.

State lives under the consuming repository's `.git/multi-agent-coordination/`,
never here. Nothing in this repository is written to at runtime.

## Scope

Something belongs here when it is useful to more than one repository and carries
no assumption about the project around it. Anything that encodes one project's
goals, queue format, or review policy belongs in that project.

The coordination skill is a cooperation and audit tool, not an authentication
boundary. Agent names are self-asserted, and a process with repository
credentials can impersonate another agent. It gives a human an auditable record
of conduct; it does not prove identity.

## Licence

[Apache-2.0](LICENSE).
