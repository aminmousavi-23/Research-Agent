# ADR-012: Use Validated Environment-Based Settings

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

The source supports CLI overrides, process environment, dotenv files, safe provider endpoint rules, and secret redaction.

## Problem Statement

How should deployment-specific provider values be supplied without coupling them to source code or leaking credentials?

## Decision

Use Pydantic `Settings` populated from python-dotenv and process environment, with CLI overrides passed explicitly. Represent the API key as `SecretStr`; validate provider values and endpoint safety.

## Alternatives Considered

- Hard-coded provider credentials: rejected as unsafe.
- Mutate process environment from dotenv: rejected because it creates hidden global state.
- Add a separate settings framework: rejected because current configuration is small and Pydantic already validates it.

## Consequences

Settings are immutable after construction and can be injected in tests. `.env.example` documents supported values.

## Trade-offs

The current configuration is single-process and environment-based; secret-manager SDK integration is deferred.

## Implementation Notes

`.env` and variants are gitignored except `.env.example`.

## References

- https://docs.pydantic.dev/latest/concepts/pydantic_settings/
- https://pypi.org/project/python-dotenv/
