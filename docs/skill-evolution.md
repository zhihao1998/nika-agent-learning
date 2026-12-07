# Skill evolution

Skill evolution learns a bundle of Markdown instructions and skills for Claude Code on NIKA network-diagnosis tasks. A Codex proposer reads search trajectories and root-cause scores, then proposes a bundle. The loop rejects bundles that contain task identifiers, compares the remaining candidates on a separate development subset, and evaluates the frozen winner against the empty baseline on Test.

## Configure NIKA and the model

Install this repository with `uv sync --frozen`. Set up a dedicated NIKA `release/0.2.0` checkout with its benchmark, lab backend, sandbox, and judge. The executor stages the bundle in that checkout. Search also requires a working Codex CLI login, Docker, and the local `nika/base:0.2.0` image.

Copy [the example config](../configs/skillevo/example.json) to `configs/skillevo/local.json` and edit it.

- Set `checkout` and `nika` to the full paths of the NIKA checkout and its `nika` executable. Set `state_dir` to a directory for this study.
- Set `model` to the model served by your OpenAI-compatible endpoint and `base_url` to its API base, such as `http://localhost:8000/v1`. The endpoint must also serve Anthropic-compatible `POST /messages` under that base for Claude Code and the executor's readiness check. Enable the serving stack's Messages API if needed.
- Set `api_key_file` to a local file containing the endpoint key. Set `base_run_config` to a NIKA run config with your sandbox and judge settings. The [native example](../configs/skillevo/nika-base-native.yaml) uses a local sandbox service. Set `concurrency` and `heavy_concurrency` to fit your host.

## Run a study

Generate the lint denylist from the installed release. Set `NIKA_CHECKOUT` to the same checkout as in the config. Use the bundled manifest for the frozen paper subsets, or use the generated manifest for a new study.

```sh
NIKA_CHECKOUT=$(realpath ../nika-020)
PYTHONPATH="$NIKA_CHECKOUT/src" "$NIKA_CHECKOUT/.venv/bin/python" \
  scripts/freeze_skillevo_subsets.py --nika "$NIKA_CHECKOUT" \
  --out runs/local-subsets.json --denylist-out runs/denylist.json

uv run python -m nika_learning.skillevo.loop init runs/skills \
  --config configs/skillevo/local.json \
  --manifest configs/skillevo/subsets-0.2.0-v2.json --denylist runs/denylist.json
uv run python -m nika_learning.skillevo.loop smoke runs/skills
uv run python -m nika_learning.skillevo.loop search runs/skills
uv run python -m nika_learning.skillevo.loop select runs/skills
uv run python -m nika_learning.skillevo.loop final runs/skills --confirm-test
```

Selection writes `runs/skills/frozen.json`. The final stage checks the bundle digest before running Test. To run one Test arm directly through the executor, use `run_test_arm.py` and pass `empty` for the baseline or the frozen bundle directory for the learned arm. Use a fresh output directory for each arm.

```sh
uv run python scripts/run_test_arm.py --config configs/skillevo/local.json \
  --manifest configs/skillevo/subsets-0.2.0-v2.json --candidate empty \
  --out runs/test-baseline
```

## CoNEXT ’27 artifacts

The experiment data is in the Google Drive package `NIKA/CoNEXT27-Experiments/agent-skill-evolution`. The analysis is in the `network-benchmark-experiments` repository under `conext27-paper/agent-skill-evolution/`.
