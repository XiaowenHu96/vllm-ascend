# DeepSeek V4.1 Flash TP8 on one Ascend 950

Use this offline harness to run the native Flash-1214 rank-zero shard and check its contributions at TP8 communication boundaries. It runs in a dedicated worker and leaves production workers unchanged.

| What you have | Start here | What you can check |
| --- | --- | --- |
| CPU and PyTorch | [CPU checks](#cpu-checks) | Run unit tests, or audit an existing capture |
| One NPU and the checkpoint | [Bypass](#bypass) | Load the shard and exercise the native compute path |
| One NPU, the checkpoint and a matching capture | [Replay](#replay) | Check the local tensors before restoring each eight-rank result |
| Eight NPUs and the checkpoint | [Record](#record) | Create a reusable reference for one or more cases |

The repository contains code and deterministic prompt generators. **Checkpoints and reference captures are private.** Obtain a matching capture through an authorized channel or make one with eight cards. Bypass alone cannot produce a correctness reference.

## Get the tools

```bash
git clone --depth 1 --branch ds41-tp8-mock https://github.com/XiaowenHu96/vllm-ascend.git
cd vllm-ascend
python -m tools.ds41_tp8.run --help
```

### CPU checks

From the checkout root, run the tests with CPU PyTorch. These tests use temporary synthetic tensors and need no model, capture or vLLM installation.

```bash
python -m unittest discover -s tools/ds41_tp8 -v
```

If you have a trusted capture, point `CAPTURE` at the parent of the case directories. Check a single case before reserving a device. Omit `--cases short` to check all five cases when available.

```bash
export CAPTURE=/data/private/tp8-reference
python -m tools.ds41_tp8.verify "${CAPTURE:?}" --cases short
```

A default short capture has five steps and 420 events. The CPU audit checks the saved structure and tensor invariants. It does not run model inference. Verify file checksums separately after copying records.

## Device setup

Use an Ascend 950 (A5) container with a working native DeepSeek V4.1 Flash-1214 TP8 installation. Mount your authorized checkpoint read-only. Expose exactly the device count for the chosen mode. Set the paths **inside the container** so the launcher and workers see the same files.

```bash
umask 077
export MODEL=/models/DeepSeek-V4.1-Flash-1214
export CAPTURE=/data/private/tp8-reference
```

This branch builds on [vLLM-Ascend PR #26202 at b6e720ba](https://github.com/vllm-project/vllm-ascend/commit/b6e720bae8e73e2b0e7a5a46ef5607238a83222c). The reference run used vLLM `770a0d5e`, vLLM-Ascend `86f638ed` with the PR runtime changes, Python 3.12.13, torch 2.13.0, torch-npu 2.13.0.post1 and CANN 9.3.0.P036. It also used FlashInfer Ascend A5 with the TP-MoE fused MLP package. Make sure its vendor directory is on `ASCEND_CUSTOM_OPP_PATH` before CANN initializes.

Use the checkout root if the plugin was built there. With a compatible prebuilt plugin, copy **only** `tools/ds41_tp8` into a fresh working directory under `tools/` and run from that directory. This keeps an unbuilt checkout from shadowing the installed plugin.

```bash
# Optional, from the checkout root in a preconfigured container
RUN_DIR=$(mktemp -d)
mkdir "$RUN_DIR/tools"
cp -R tools/ds41_tp8 "$RUN_DIR/tools/"
cd "$RUN_DIR"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import vllm_ascend; print(vllm_ascend.__file__)'
```

### Bypass

Expose one NPU. Start with a short request and an eight-request batch.

```bash
python -m tools.ds41_tp8.run bypass --model "${MODEL:?}" --cases short mixed
```

The worker creates real single-process groups. Its TP coordinator reports eight logical ranks during model construction and execution. AllReduce returns a copy of the local partial sum. AllGather repeats the rank-zero slice on the requested axis. Generated IDs in this mode have no accuracy meaning.

### Replay

Expose one NPU. Mount the existing reference read-only. Use zero tolerances for a native baseline.

```bash
python -m tools.ds41_tp8.run replay --model "${MODEL:?}" --directory "${CAPTURE:?}" \
    --cases short --rtol 0 --atol 0
```

Look for `PASS replay short` and `exact_events` equal to 420 with the default five tokens. Remove `--cases short` to replay all five cases. The reference run matched 2,100 of 2,100 local contributions across the full set.

A failure such as `step1/L3/attention/sum` identifies the first Decode step, layer 3 and the local Attention output before AllReduce. Replay checks the local tensor **before** returning the recorded sum or gathered tensor. The default tolerances are elementwise `--rtol 0.01 --atol 0.01`. They do not implement a relative L2 threshold.

### Record

Expose eight NPUs and set `CAPTURE` to a fresh, absolute, writable path outside Git. Protect captures like the checkpoint because they contain activations and logits. The five default cases used about 3.11 GiB on disk.

```bash
python -m tools.ds41_tp8.run record --model "${MODEL:?}" --directory "${CAPTURE:?}"
python -m tools.ds41_tp8.verify "${CAPTURE:?}"
```

For a smaller run append `--cases short` to both commands. Keep the complete case directories together. To reuse a recording, supply the same `--tokens` and select only recorded cases.

## Inputs and scope

The [runner](run.py) uses eager text inference, TP8, DP1 and PP1 with EP, sequence parallelism, speculative decoding and prefix caching disabled. [Fixed English prompts](cases.py) are tokenized and truncated to the requested lengths. One Prefill produces the first greedy sample and four Decode steps produce the rest by default.

| Case | Prompt lengths | What to check |
| --- | --- | --- |
| short | 15 | Baseline single-request decode |
| tiny | 2 | Very short compression history |
| window | 127 | Cross the 128-token sliding window and block boundary |
| mixed | 7, 15, 31, 63, 126, 127, 128, 129 | Eight independent requests with different positions and compression phases |
| sparse | 1151 | More than 512 compressed positions at a compression ratio of two |

Re-record after changing prompt IDs, request order, batching, checkpoint, execution path or token count. The runner checks the config and index digests and exact token IDs. The index digest does not authenticate the weight files. Keep the weights immutable and track runtime versions separately.

Each case has a `case.json` with inputs, settings, scheduler steps and output IDs, a `trace.json` with event and shard counts, and ordered `trace-*.pt` files. [verify.events](verify.py) yields each event name, rank-zero tensor and complete TP8 result. Each step covers the embedding reduction, two reductions per decoder layer, two Engram gathers and the final vocabulary gather. Prefill rebuilds cache state.

**Limits.** Replay restores the other ranks' contributions and the final gathered logits. Matching token IDs cannot establish end-to-end model accuracy. The harness runs native vLLM-Ascend only. It does not launch MegaKernel, test physical communication on one card or measure TPOT.
