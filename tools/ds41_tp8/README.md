# DeepSeek V4.1 Flash TP8 on one Ascend 950

Run these commands from the checkout root in a compatible vLLM-Ascend environment. The offline runner uses the native 1214 checkpoint, eager execution, TP8, DP1 and PP1 with EP, sequence parallelism, speculative decoding and prefix caching disabled. The runner assumes a compatible A5 FlashInfer TP-MoE package and matching torch-npu. It does not register any production plugin or start a service.

## Workflow

Mount the model read-only. Set `MODEL` to its directory and `CAPTURE` to an absolute directory outside Git. The runner and worker processes must see the same files. Give the directory the same access controls as the checkpoint. Captures include activations and logits.

Expose exactly one idle NPU for bypass.

```bash
python -m tools.ds41_tp8.run bypass --model "$MODEL" --cases short mixed
```

The single worker uses real singleton process groups. Only its TP coordinator reports eight logical ranks during model construction and execution. The worker loads rank zero's real shards. An AllReduce returns a copy of the local partial sum. An AllGather repeats the rank-zero slice on the requested axis. Token IDs in this mode have no accuracy meaning. The tests do not measure TPOT.

Expose eight idle NPUs for recording. Use a fresh capture directory.

```bash
python -m tools.ds41_tp8.run record --model "$MODEL" --directory "$CAPTURE"
```

Copy the complete directory to the replay host. Expose one idle NPU for replay. The final command runs on CPU with just PyTorch.

```bash
python -m tools.ds41_tp8.run replay --model "$MODEL" --directory "$CAPTURE"
python -m tools.ds41_tp8.verify "$CAPTURE"
```

Use `--cases` to select the same cases for a smaller run. The default requests five tokens, comprising one sample from prefill and four decode steps. Choose the same `--tokens` at capture and replay. Re-record after changing the checkpoint, prompt IDs, batch composition, scheduling or token count. Keep the weight files immutable. The runner compares the config and index digests and exact token IDs. The index digest does not authenticate shard contents.

| Case | Prompt lengths | What to check |
| --- | --- | --- |
| short | 15 | Baseline single-request decode |
| tiny | 2 | Very short compression history |
| window | 127 | Cross the 128-token sliding window and block boundary |
| mixed | 7, 15, 31, 63, 126, 127, 128, 129 | Eight independent requests with different positions and compression phases |
| sparse | 1151 | More than 512 compressed positions at a compression ratio of two |

## Evidence

Each case contains `case.json` with the input IDs, model identifiers, settings, step sizes and greedy output IDs. The worker writes ordered CPU tensor batches to `trace-*.pt` and event counts to `trace.json`. Use complete captures from trusted sources. The Python iterator `tools.ds41_tp8.verify.events` yields the step, site and operation as one name, the local tensor, and the collective result. The checks cover the embedding reduction, two reductions per decoder layer, both Engram gathers and the vocabulary gather. Prefill rebuilds KV and compressor state. There is no separately serialized KV snapshot.

During replay, each rank-zero input to a collective is compared to the corresponding saved contribution **before** the saved result is returned. Floating point comparisons default to `--rtol 0.01 --atol 0.01`. Set both to zero for strict comparisons. The summary includes an exact event count. Replay checks the output IDs, but the sampled logits include captured values from all ranks. Other ranks' computation, communication ordering across ranks, end-to-end accuracy and latency still require a real TP8 run.

## CPU regression tests

```bash
python -m unittest discover -s tools/ds41_tp8 -v
```
