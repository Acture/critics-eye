# MotifBench Harbor Parity (`Acture/critics-eye@harbor-parity`)

Standalone upstream Scenario-2 harness for the MotifBench Harbor adapter ([harbor-index/adapters#35](https://github.com/harbor-index/adapters/pull/35)). It does not import a Harbor checkout. Both sides run `mini-swe-agent@2.2.8` with the dated snapshot `openai/gpt-5.4-mini-2026-03-17` and `reasoning_effort: none`, through LiteLLM chat completions (`openai_chat_completions`) against the official OpenAI endpoint. Both sides use an identical YAML configuration, the same 1800 s agent timeout, and byte-identical rendered `instruction.md` prompts. Harbor side: Harbor 0.27.0 from PyPI (`uv tool install harbor`).

## Shared Setup

- Dataset pin: [`Acture/MotifBench`](https://huggingface.co/datasets/Acture/MotifBench) @ `12fadc6a46aa8d2fcc7848777574122afeccf59f`
- Tasks: 12 contiguous Act-respecting scene-group tasks covering 270 cleaned query lines and 218 candidate motifs
- Read-only workspace inputs: `/app/macbeth.txt`, `/app/macbeth.pdf`, `/app/motifs.json`, `/app/queries.json`
- Agent image toolchain: `python:3.13-slim`, `pypdf==7.1.1`, `uv tool install --python 3.12 mini-swe-agent==2.2.8 --with 'litellm[mcp]' --with orjson --with fastapi`
- Config: `mini_swe_agent.yaml` (`step_limit: 40`, `cost_limit: 1.0`, `environment.timeout: 60`, `drop_params: true`), layered on `-c mini`
- Scoring: `evaluate.py` (`Hit@5` micro & macro, `Hit@1`, `Hit@10`, `MRR@20`, `nDCG@10`)

`OPENAI_API_KEY` is read from the process environment and passed to Docker via `-e OPENAI_API_KEY`; it is never written into the image, config files, or logs.

## Oracle & Dry-Run Verification (No Paid API Calls)

When `--data-dir` is omitted, `run_parity_mini_swe_agent.py` automatically downloads the pinned revision from Hugging Face (`Acture/MotifBench@12fadc6a46aa8d2fcc7848777574122afeccf59f`):

```bash
python3 scripts/motifbench_harbor/run_parity_mini_swe_agent.py \
  --mode oracle \
  --granularity scene-group \
  --split parity \
  --runs 1 \
  --output-dir /tmp/motifbench-oracle
```

`--mode dry-run` stages `/app` and prints the exact `mini-swe-agent` command without starting Docker or calling the API. Run the parity unit tests with:

```bash
pytest --noconftest tests/test_motifbench_harbor_parity.py
```

## Paid Original-Side Parity Run

Set `OPENAI_API_KEY` in the environment, then run:

```bash
python3 scripts/motifbench_harbor/run_parity_mini_swe_agent.py \
  --mode mini-swe \
  --split full \
  --model openai/gpt-5.4-mini-2026-03-17 \
  --reasoning-effort none \
  --agent-version 2.2.8 \
  --timeout-sec 1800 \
  --concurrency 3 \
  --runs 1 \
  --output-dir ./parity_out/run1
```

The model, reasoning effort, agent version and timeout shown are the defaults. Repeat for `run2` and `run3`, interleaving with the Harbor runs (original run 1 → Harbor run 1 → original run 2 → …). Each task runs in a fresh container (`motifbench-original-<task>-<hex>`, `--cpus 1 --memory 2048m`) executing:

```text
mini-swe-agent --yolo --model=openai/gpt-5.4-mini-2026-03-17 --task=<instruction> \
  --output=/logs/agent/mini-swe-agent.trajectory.json --cost-limit 1.0 \
  -c mini -c model.model_kwargs.timeout=3600 -c mini_swe_agent.yaml \
  -c model.model_kwargs.reasoning_effort=none \
  -c "model.model_kwargs.api_key=$MINI_SWE_AGENT_MODEL_API_KEY_JSON" \
  -c model.model_kwargs.custom_llm_provider=openai \
  -c model.model_class=litellm --exit-immediately
```

`collect_parity.py` scores the original and Harbor run directories over the same task list. It writes per-run arrays and mean ± sample SEM, checks range overlap, and compares results per task. It also counts API calls and checks every response's `model` field against `gpt-5.4-mini-2026-03-17`:

```bash
python3 scripts/motifbench_harbor/collect_parity.py \
  --tasks-root /path/to/adapters/datasets/motifbench \
  --original ./parity_out/run1 --original ./parity_out/run2 --original ./parity_out/run3 \
  --harbor /path/to/jobs/run1 --harbor /path/to/jobs/run2 --harbor /path/to/jobs/run3 \
  --output ./parity_summary.json
```

## Harbor-Side Parity Run

From the `harbor-index/adapters` repository root (after `cd src/motifbench && uv run motifbench --output-dir ../../datasets/motifbench`):

```bash
uv tool install harbor   # Harbor 0.27.0 from PyPI was used for the measured runs
harbor run -c src/motifbench/run_motifbench_parity.yaml --job-name motifbench-parity-run1
harbor run -c src/motifbench/run_motifbench_parity.yaml --job-name motifbench-parity-run2
harbor run -c src/motifbench/run_motifbench_parity.yaml --job-name motifbench-parity-run3
```

`run_motifbench_parity.yaml` pins `openai/gpt-5.4-mini-2026-03-17`, `reasoning_effort: none`, `override_timeout_sec: 1800` and `n_concurrent_trials: 3`.

## Measured Results (2026-12-14)

3 interleaved runs per side, `--split full` (12 tasks, 270 queries), `mini-swe-agent==2.2.8` + `openai/gpt-5.4-mini-2026-03-17`, `reasoning_effort: none`, timeout 1800 s, concurrency 3. Original side used this harness at `2f2ce1edd85e86150942f3f9e93abdaa226f3837`; Harbor side used Harbor 0.27.0 (PyPI). Values are mean ± sample SEM (`stdev / sqrt(3)`).

| Metric | Original | Harbor | Original runs 1–3 | Harbor runs 1–3 |
| --- | --- | --- | --- | --- |
| Hit@5 (micro) | 0.2593 ± 0.0161 | 0.2568 ± 0.0045 | 0.2556, 0.2333, 0.2889 | 0.2481, 0.2630, 0.2593 |
| Hit@1 (micro) | 0.0716 ± 0.0049 | 0.0790 ± 0.0033 | 0.0815, 0.0667, 0.0667 | 0.0741, 0.0852, 0.0778 |
| Hit@10 (micro) | 0.2642 ± 0.0173 | 0.2568 ± 0.0045 | 0.2593, 0.2370, 0.2963 | 0.2481, 0.2630, 0.2593 |
| MRR@20 (micro) | 0.1413 ± 0.0064 | 0.1427 ± 0.0040 | 0.1475, 0.1285, 0.1480 | 0.1382, 0.1506, 0.1394 |
| nDCG@10 (micro) | 0.1271 ± 0.0078 | 0.1273 ± 0.0042 | 0.1282, 0.1130, 0.1400 | 0.1228, 0.1358, 0.1233 |
| Hit@5 (macro) | 0.2661 ± 0.0127 | 0.2618 ± 0.0083 | 0.2685, 0.2430, 0.2869 | 0.2486, 0.2771, 0.2596 |

- Run ranges overlap on every metric.
- API calls per run: original 55 / 58 / 55, Harbor 52 / 54 / 56. Every response reports `gpt-5.4-mini-2026-03-17`, with 0 reasoning tokens and 0 agent errors.
- Step-0 prompts are byte-identical for all 36 original/Harbor task pairs.
- Offline rescore of all saved `predictions.json` files (both sides) against the committed verifiers: max absolute difference `0.0`.
- Cost: original $0.5083, Harbor $0.5032 (3 runs each).
