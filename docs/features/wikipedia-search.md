# Feature: Wikipedia Article Search

## Purpose and problem

Retrieve relevant article titles, excerpts, stable source IDs, and links for a research question without needing a search API key.

## Responsibilities

`infrastructure/wikipedia.py` talks to one MediaWiki edition. `application/tools.py` exposes the provider as a bounded agent tool.

## Workflow and interactions

The provider issues a MediaWiki `action=query` search request, validates the response, removes markup from snippets, and forms a source ID from edition and page ID. It does not request article pages or follow returned links.

## LangChain components

The adapter itself is framework-neutral; `WikipediaToolFactory` exposes it through LangChain's async `StructuredTool`.

## Implementation details

Language code, query length, result limit, timeout, and ASCII user agent are validated. Redirect following is disabled. Returned results are capped to requested limit and continuation informs `limit_reached`.

## Errors and edge cases

Transient status/transport/timeout failures may retry. Permanent HTTP or invalid protocol responses return `SearchProviderError`. Empty result arrays are valid. Snippet text may be absent.

## Testing

`tests/test_wikipedia.py` uses `httpx.MockTransport` for parameter, URL, snippet, limit, language, and failure paths.

## Extension

Implement the existing `SearchProvider` protocol for another source, preserving stable IDs and safe excerpts.
