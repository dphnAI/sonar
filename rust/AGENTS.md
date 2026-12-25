# Alternative Frontend to Sonar Engine in Rust

This project aims to implement an alternative frontend to the Sonar Engine in Rust, providing a more efficient and robust interface for interacting with the engine. Currently it's still in the very early stage and is actively evolving.

## Coding Styles

- Always use workspace dependencies for Cargo crates.
- Prefer splitting code into multiple smaller modules and files for better organization and readability, rather than putting everything in a single file.
- When refactoring or reconstructing code, always preserve the original comments and documentation VERBATIM, if applicable.
- If not specified, default to writing concise Rust documentation and comments that match the style of the existing codebase when generating code.
- When migrating code from Python or any other language, preserve the original documentation comments whenever they still make sense in the Rust code.
- Although you might be asked to only implement or migrate minimal functionality at the beginning, you should still leave necessary `TODO` comments in the code for the future improvements of the lacked features, so that it's easier for the next iteration to build upon the existing codebase.
- Derive the initial state from the real rendered prompt, such as a reasoning block the chat template already opened. Where the parser receives decoded tokens, match structural markers by token identity rather than by spelling alone (search for `Marker::token`), and preserve whitespace and chunk boundaries.
- Parse JSON files from a model checkpoint (`config.json`, `tokenizer_config.json`, processor configs, `chat_template.json`) with `parse_checkpoint_json`, which, like Python's `json`, accepts the bare `NaN` and `Infinity` some of them contain. JSON that is not a checkpoint file (request bodies, model output, CLI values) stays on `serde_json`.
- When writing parsers with `winnow`:
    - Prefer a declarative parser shape over imperative step-by-step parsing, as long as it's more readable and maintainable.
    - Prefer tuple-based parser composition over calling `parse_next` one parser at a time.
    - Prefer built-in combinators and token parsers before adding local helpers.
    - Add short documentation comments like `Parse a ..` to all local parser/combinator functions.
    - Reuse existing utilities from `utils` module as much as possible, and add new ones there if needed.
- Rust error handling:
    - Never call `to_string()` directly on an error value.
    - Use `ToReportString` or `AsReport` by `thiserror-ext` instead.
    - For `Error` variants that are primarily free-form text, prefer a struct variant with a `message: String` field. `thiserror_ext::Macro` will auto-derive `foo!(...)` and `bail_foo!(...)` helper macros from that shape.
        - Use `foo!(...)` when you need to construct an error value inside an expression, such as `Err(foo!(...))`, `.ok_or_else(|| foo!(...))`, or `Err::<(), _>(foo!(...))?`.
        - Use `bail_foo!(...)` only in statement positions where you want to exit the current `Result`-returning function immediately. Prefer it over `return Err(foo!(...))` in those cases.
        - If a variant has extra structured fields, prefer the generated macro form `foo!(field = value, "message")` rather than manually writing `Error::Foo { ... }`.
- Since the project is still in early stage, it's fine to break API and make non-backwards-compatible changes as needed.
- Currently the project is only targeting Unix-like platforms, so it's fine to use Unix-specific APIs without extra compatibility layers like `cfg(unix)`

## Request validation

Define each request invariant once (single source of truth), in the lowest layer that owns its semantics:

- **Wire parsing (`serde`)**: JSON shape, field types, and closed wire enums. HTTP handlers take `Result<Json<T>, JsonRejection>` directly (which extracts `body.<path>` on data errors); do not add `validator` derive macros or duplicate bounds onto DTO structs.
- **Route boundary (`sonar-server` `validate.rs` / `convert.rs`)**: protocol-only invariants that lower crates do not see (such as `stream_options` requiring `stream`, `top_logprobs` requiring `logprobs`, or route-specific `metadata` limits), lowering-time format conversions, and server-state or per-route policy checks (`model_names.check`, `SONAR_MAX_N_SEQUENCES`). Keep temporary rejections of unimplemented fields isolated in `reject_unsupported_fields`.
- **Shared domain (`sonar-text` / `sonar-chat`)**: cross-route rules — sampling parameter bounds, `max_tokens >= 1`, `min_tokens <= max_tokens`, logprobs, stop strings (non-empty and `SONAR_MAX_STOP_STRINGS`), token IDs and vocab bounds, `cache_salt`, prompt length and truncation, chat messages, tools, templates, and multimodal limits.
- **Fault classification and `param`**: `sonar_text::Error::kind()` and `sonar_chat::Error::kind()` classify every variant exhaustively into `ErrorKind::InvalidRequest { param }` (HTTP 400, gRPC `INVALID_ARGUMENT`), `ErrorKind::Unprocessable` (well-formed but names content that cannot be used, such as a media URL that cannot be fetched: HTTP 422, gRPC `INVALID_ARGUMENT`), `ErrorKind::Unavailable` (a request that cannot be taken now: HTTP 503, gRPC `UNAVAILABLE`) or `ErrorKind::Internal` (HTTP 500, gRPC `INTERNAL`). Each transport maps the kind once, wherever the error surfaces: preparation, submission or the output stream. Report the shared layer's canonical `param` name without per-protocol remapping, and leave `param` as `None` only for cross-field or non-field errors.

Upper stages may call the owner's check early to short-circuit before expensive work such as chat template rendering or outbound media fetches.

## Testing

- Before adding tests, identify the module's purpose, its input/output contract, the failure being guarded against, and the cheapest level that catches it (unit before integration before end-to-end).
- Reuse existing test modules, fixtures, and helpers before creating new ones.
- Test observable behavior through public APIs, and make the intent clear in the test name or a short comment/doc comment when needed.
- Keep tests minimal: one behavior per test and the smallest setup that exercises it.
- Prefer snapshot testing with the `expect-test` crate over writing multiple `assert_eq!` statements on individual fields. Use `expect_test::expect![[...]].assert_debug_eq(...)` to snapshot the `Debug` output of the entire struct.
    - Write `expect![[""]]` as a placeholder first, then run `UPDATE_EXPECT=1 cargo test` to auto-fill the snapshot content.
    - For values containing non-deterministic data (e.g., UUIDs), set them to a fixed value like `"<placeholder>"` before snapshotting.
- In tests, avoid hand-writing full request struct literals when only a few fields matter. Prefer test fixtures such as `for_test()` with struct update syntax, so newly added fields do not force mechanical edits across many tests.
- Prefer deterministic synchronization in async and integration tests, such as channels, barriers, explicit handshakes, or observable state transitions, instead of `sleep`-based timing assumptions.
    - Use `sleep` only as a last resort when there is no better observable synchronization point.
- Always run test with `cargo nextest run` instead of `cargo test`, if available, as it's much faster.
