# gRPC protocol

This directory contains Sonar's gRPC schema. Rust builds use these local files.
The Buf configuration supports local schema linting. Sonar does not configure
automatic publication to a Buf registry or crates.io.

The `sonar-proto` workspace crate exposes the Prost message types and Tonic
client and server modules for inference, control and KV events. It includes the
canonical `.proto` files and generates bindings using `protox` and
`tonic-prost-build`; a separately installed `protoc` is not required.

`Control.GetServerInfo` exposes effective attention block-size metadata for
context-parallel deployments. Review both protobuf wire compatibility and the
generated Rust API when updating the schema: an additive wire-compatible field
can still require changes to Rust struct initializers.

## Sonar sampler extensions

The OpenAI chat and completion APIs accept Sonar's sampler fields at the top
level, including DRY, XTC, dynamic temperature, no-repeat n-grams, top-a,
tail-free, eta/epsilon, typical, smoothing, top-nsigma, Mirostat, and skew.
They are forwarded through the same text lowering path as engine-native
requests, including tokenizer-based DRY sequence-breaker resolution.

gRPC clients set the corresponding fields in
`GenerateRequest.sonar_sampling`. Omitted scalar fields use the shared
Python sampling defaults, not protobuf zero values. The
`dry_sequence_breakers` wrapper distinguishes an omitted list from an
explicitly empty one; `dry_sequence_breaker_ids` accepts already-tokenized
breakers.

`GenerateRequest` uses the upstream field numbers for `media_io_kwargs` (19),
`stream_interval` (20) and `extra_args_json` (21). Sonar uses field 1000 for
`sonar_sampling`. Regenerate client bindings from this schema before upgrading
a client that sent samplers at field 19.

## Schema conventions

Carry a free-form JSON object in a `string` field named `*_json`, not in a
`google.protobuf.Struct`: `Struct` numbers are doubles, so integers beyond
2^53, such as 64-bit block hashes, lose precision. The existing `Struct` fields
are to be deprecated: on requests each one shares a oneof with its `*_json`
form, and responses set both. Options with a fixed set of keys get a typed
message instead.

## KV cache events

`KvEvents.SubscribeKvEvents` streams the KV cache events of an engine started
with `--kv-events-config '{"enable_kv_cache_events": true}'`, one stream per
data-parallel rank, with the same batches and sequence numbers as the engine's
ZMQ publisher. Start the frontend with `--grpc-port`; no separate KV event
port needs configuring: at startup the frontend gives each engine a private
events address, which the publisher binds in addition to
its configured endpoint: IPC when every engine it connects to runs on its node,
and TCP on each engine's own node otherwise (under
`SONAR_USE_RUST_FRONTEND=1 sonar serve`, only for the engines on other nodes).
`Control.GetKvEventSources` lists the stream as a source with transport `grpc`.

The stream carries live batches only, from the next one the engine publishes;
the frontend keeps no history and does not replay. As with a ZMQ subscriber, a
gap in the sequence numbers means batches were lost.

Each batch is one gRPC message. Requests that set `kv_cache_report_mode=full`
can produce batches above the 4 MiB that gRPC clients accept by default, so
subscribers should raise their receive limit.
