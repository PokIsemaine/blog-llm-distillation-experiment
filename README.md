# SFT, RL, and OPD under a shared prefix budget

Experiment repository for the article
[SFT、RL 和 OPD 在改变什么](https://github.com/PokIsemaine/blog).

The experiment separates two factors that method names usually mix:

1. where the training prefix comes from: a fixed teacher completion or the
   current student rollout;
2. what supervision is attached to that prefix: a hard label, an
   already-sampled teacher score, a full teacher distribution, or a result
   reward.

The main task is Countdown. The repository is built in three levels:

| Level | What it establishes | Hardware |
| --- | --- | --- |
| smoke | data access, parser, checkpoint loading, one optimizer step per arm | 1 x 24 GB GPU, target |
| Tier A | 0.5B student x 4B teacher factor matrix and pipeline comparisons | 1 x 24 GB GPU, target |
| Tier B | 1.5B student anchors to test whether directions survive model scale | 1 x 48 GB GPU |

## Current status

The repository currently contains the executable skeleton, pinned data
references, parser tests, and environment checks. The training runner is the
next implementation step and has not produced results yet.

## Quick start

```sh
uv sync --extra dev
./scripts/smoke.sh
```

`smoke.sh` currently checks that the pinned data files are reachable, the
Countdown parser accepts known-good and rejects known-bad completions, and a
result manifest can be written. It does not train a model yet.

On a GPU host, run the preflight:

```sh
./scripts/preflight.sh
```

The preflight prints GPU memory, CUDA visibility, and whether the pinned model
and dataset files can be resolved. It does not download model weights.

## Full reproduction

```sh
./scripts/run.sh --config configs/full.yaml
```

This command is intentionally gated until the trainer lands. The full
configuration and budget are in [`REPRODUCE.md`](REPRODUCE.md).

## Layout

```text
configs/          smoke and full experiment definitions
data/             pinned dataset references and checksums
src/distill_lab/  parser, data, environment, and runner code
scripts/          entry points
results/          manifest and raw run records
```

## Scope

The experiment measures method behavior on one verifiable arithmetic task. It
does not establish that the same ordering holds for code editing, agentic
tools, or open-ended generation. Those require a second task.

## Licenses

Code in this repository is Apache-2.0. The Countdown dataset and Qwen model
weights keep their upstream licenses. See [`data/README.md`](data/README.md).
