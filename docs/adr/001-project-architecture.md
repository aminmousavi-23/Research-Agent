# ADR-001: Use a Small Clean Architecture

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The source separates domain models, orchestration, providers, configuration, and CLI code. The new project needs to replace its handwritten model/tool loop while keeping those responsibilities testable.

## Problem Statement

How should a standalone implementation separate report policy, LangChain orchestration, external services, and the command-line boundary?

## Decision

Use a `src` package with domain, application, infrastructure, and presentation modules. Keep policy and Pydantic report types in the domain/application boundary. Compose concrete providers in the CLI.

## Alternatives Considered

- One module: rejected because it combines provider details, policy, and presentation.
- A large ports-and-adapters framework: rejected because this workflow has two provider boundaries and one composition root; further abstraction would not improve current changes.

## Consequences

Provider substitutions and policy tests can happen independently. The application imports LangChain for its agent boundary, while domain types stay provider-neutral.

## Trade-offs

The structure has more files than a prototype, but module count stays proportional to actual boundaries.

## Implementation Notes

See `src/research_agent/domain`, `application`, `infrastructure`, and `presentation`.

## References

- [Architecture](../architecture.md)
- Source project analysis: `docs/project-analysis.md`
