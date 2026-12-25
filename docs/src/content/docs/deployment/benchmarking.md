---
title: Benchmark with sonar bench
description: Measure Sonar latency, throughput, startup, and online serving.
---

Use `sonar bench` for repeatable measurements. Record the command, model
revision, Sonar commit, hardware, and server configuration with each result.

List the benchmark commands in the installed version:

```bash
sonar bench --help
```

The available commands include `latency`, `throughput`, `serve`, `startup`,
`forward`, `perf`, `mm-processor`, and `sweep`.

## Measure one offline batch

`latency` loads the model in the benchmark process. It measures repeated
execution of one fixed batch after warm-up.

```bash
sonar bench latency \
  --model Qwen/Qwen3-8B \
  --input-len 512 \
  --output-len 128 \
  --batch-size 8 \
  --num-iters-warmup 10 \
  --num-iters 30 \
  --output-json latency.json
```

This benchmark disables prefix caching by default. Random token prompts would
otherwise reuse cached blocks across iterations.

Use it to compare kernels or engine settings with one controlled batch. It does
not model queueing or arrival rate.

### Measure exact forward shapes

`sonar bench forward` measures fixed batches in one-shot CUDA graphs. Timing
includes target sampling by default; use `--exclude-sampling` to omit it.
It excludes CPU overhead and serving capture-bucket padding, so use serving
benchmarks to measure those costs.

With speculative decoding, timing includes rejection sampling and draft
proposal. `--exclude-drafter` omits the proposal. The drafter assumes all draft
tokens were accepted, independently of rejection results, so this benchmark
does not predict end-to-end acceptance-dependent latency.

## Measure offline throughput

```bash
sonar bench throughput \
  --model Qwen/Qwen3-8B \
  --dataset-name random \
  --input-len 512 \
  --output-len 128 \
  --num-prompts 1000 \
  --output-json throughput.json
```

Use a real dataset when prompt length, stop tokens, or chat templates affect
the result. Random prompts are useful for a shape-controlled comparison.

## Measure a running server

Start Sonar in one terminal:

```bash
sonar serve Qwen/Qwen3-8B \
  --served-model-name qwen3
```

Run the client benchmark from another terminal:

```bash
sonar bench serve \
  --backend openai \
  --base-url http://127.0.0.1:2242 \
  --model qwen3 \
  --dataset-name random \
  --input-len 512 \
  --output-len 128 \
  --request-rate 8 \
  --num-prompts 1000 \
  --save-result
```

`request-rate` controls offered load. Test several rates. The service reaches
saturation when queueing increases latency faster than completed throughput.

Set a maximum concurrency when production has an admission limit. Use the same
API key and proxy path that production clients use when you need an end-to-end
measurement.

For structured decisions, use `--backend sonar-systemone --endpoint /v1/systemone`
or `--backend openai-decisions --endpoint /v1/decisions`.
Use one text prompt per request (`random` or custom JSONL); batched prompts
are rejected. These backends measure latency, throughput, and input usage,
not decision accuracy. They let the server apply the template.

SPEED-Bench input preparation now comes from
[NVIDIA-NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym/blob/main/benchmarks/speed-bench/prepare.py).
Download and inspect the script, then run it with `--format raw --config all`.
`--output-dir` selects its destination; Gym's other formats are not accepted
by this benchmark.

For synthetic video, `--random-mm-video-encode-fps` changes the container's
FPS metadata, not the model's sampling policy. Match the model's native
sampling rate so processed frame counts match the intended workload.

## Measure startup

```bash
sonar bench startup \
  --model Qwen/Qwen3-8B \
  --output-json startup.json
```

The startup benchmark separates cold and warm runs. Warm runs reuse model and
compilation caches. Run it on the same storage used by production.

By default this measures engine construction. To measure a new server's
first usable response, pass its complete command:

```bash
sonar bench startup \
  --serve-cmd 'sonar serve Qwen/Qwen3-0.6B --port 8100' \
  --num-iters-cold 1 --num-iters-warmup 1 --num-iters-warm 3 \
  --output-json startup.json
```

The address must be idle. Each iteration starts a fresh server and measures
launch-to-`/health` and launch-to-first-nonempty streamed completion text.
Only starts whose complete text and returned token IDs match the first
completed start enter summaries. Empty/EOS-only completions, missing
`/v1/completions`, or token changes across starts fail verification, but
per-iteration JSON retains observed timings.

Cold runs empty Sonar, TorchInductor, and Triton caches; other library caches
follow the environment. Warmup and warm runs reuse caller caches.
`--server-ready-timeout` defaults to 1800 seconds. JSON includes server-log
paths. Shutdown allows 30 seconds after SIGTERM; a timeout fails the iteration,
skips subsequent starts, and kills remaining process-group workers.

## Inspect sparse attention benchmarks

Sparse MLA attention benchmarks report `actual_sparse_mla_route`; inspect it
instead of inferring the executed kernel from the requested prefill backend.
Python callers set `BenchmarkConfig.sparse_mla_route` to a
`SparseMLAPrefillRoute` enum or leave it `None` for automatic routing.
The old boolean/string route overrides are removed. `prefill_backends`
comparisons force dense MHA up to top-k 2048, otherwise masked MHA, which
requires FA4. Unsupported backends and FP8-output comparisons on sparse MQA
fail rather than silently time another route.

## Run parameter sweeps

```bash
sonar bench sweep --help
```

Sweep commands can run serving or startup experiments and plot results. Keep
the model revision and workload fixed while the sweep changes engine settings.

Useful sweep variables include `max_num_seqs`, `max_num_batched_tokens`,
`gpu_memory_utilization`, and speculative depth. Reject combinations that
change the accepted workload.

Sweep shutdown terminates workers in the server's process group. Workers that
detach into a different process group need separate cleanup.

## Standalone upstream harnesses

`benchmarks/multi_turn/benchmark_serving_multi_turn.py` supports API keys,
custom headers, configurable timeouts and retries. Record these settings
with results because they change failure accounting and offered load.
It accepts Hugging Face model identifiers as well as local tokenizer paths.

`benchmarks/benchmark_serving_structured_output.py --random-prefix-len N`
prepends one seeded token prefix to every prompt. The default is zero.
This controls prefix reuse independently of the structured-output workload.

Use `benchmarks/kernels/benchmark_lora.py` for dense and fused-MoE LoRA
measurements. The duplicate `benchmarks/benchmark_lora.py` is removed.
Kernel timings do not establish end-to-end serving improvements.

## Interpret results

Compare time to first token, inter-token latency, request latency, and completed
throughput. Report percentiles instead of only an average.

Warm up every configuration. Save JSON output and check that each run completed
the same number of requests. A faster result with request failures is invalid.

Peak output throughput is an estimate over fixed, nonoverlapping one-second
buckets, weighting streamed outputs by each request's mean tokens per output.
Variable chunk sizes, especially speculative output, can bias it above or
below a peak computed from exact per-chunk token counts.

For P/D synthetic tests, `PrefillBenchConnector` can bypass a configured
number of cached prompt tokens. Its `uncached_prompt_tokens` must be positive,
prefix caching must be disabled, and prefill output length must be one.
Do not treat its simulated cache behavior as an end-to-end transfer benchmark.
