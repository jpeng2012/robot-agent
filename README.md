# robot-agent

Research code for LLM-driven robot manipulation: planning with typed skills, learned manipulation policies, and coding agents that write, test and repair robot programs.

**Simulation only.** No physical robot was used, and nothing here is safety validation. Most experiments are small, and negative results are reported alongside positive ones.

## What we found

> A coding agent can write a useful robot program when the task is observable, success can be scored and it can try repeatedly. A system that improves itself was not shown.

| Work | Result | Read more |
|---|---|---|
| **Planning with a local LLM** | Checking each plan before acting solved 6 of 6 scenarios with 16 model calls; acting step by step solved 5 of 6 with 66. On a larger held-out benchmark, 71 of 96 episodes succeeded | [F036](docs/robot_agent_f036_findings.md), [F040](docs/robot_agent_f040_findings.md) |
| **V1: cup from a drawer** | One complete task on a development scene, over the official step limit. No success rate is claimed | [V1](docs/robot_agent_v1_complete_task_findings.md) |
| **V2: learned skills** | Held-out single-object grasp and place rose from 73.1% to 94.4%. Wrong or missing state information caused most remaining failures | [baseline](docs/robot_agent_v2_baseline.md), [failure analysis](docs/robot_agent_v2_f068_findings.md) |
| **Agent-written skills** | Agents wrote reusable programs in a 2D domain and for 3D wrench hanging. Changing the acquisition procedure did not help | [November summary](docs/agent_november_research_summary.md) |
| **DDCE: is a skill really missing?** | Testing remedies from the exact moment a robot got stuck showed that four apparent gaps were not missing skills. The full acquire, keep and reuse cycle never ran | [final report](docs/scale001/m10/ddce/DDCE_FINAL_REPORT.md) |

## Quick start

Needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/). The basic agent runs on a small built-in tabletop simulation, with no GPU, simulator or API key.

```bash
uv sync
uv run robot-agent --backend policy --scenario happy   # rule-based agent
uv run robot-agent --backend scripted --scenario slip  # a grasp fails once and is retried
uv run pytest
```

With a local model through [Ollama](https://ollama.com):

```bash
ollama pull qwen3:8b
uv run robot-agent --backend ollama --model qwen3:8b
```

### Tests

Tests that need unpublished records, simulators, a model server or extra packages are skipped, and so is one with a timing race. They are listed in [tests/not_runnable_here.txt](tests/not_runnable_here.txt). `RUN_ALL_TESTS=1 uv run pytest` tries them anyway.

## What is here

| Path | Content |
|---|---|
| [src/robot_agent/](src/robot_agent) | The core: skills, agent loop, plan checker, executor, memory, code sandbox |
| [tests/](tests) | Tests for the core and the experiments |
| `f0*.py`, `v1_*.py` | Planning benchmarks and the V1 drawer task |
| `v2_*.py` | V2 learned manipulation |
| `ag0*.py`, `vabar*.py`, `per0*.py` | Agent-written skills, and perception for wrench hanging |
| `scale001_*.py`, `m6_*.py` to `m10_*.py`, `m8_candidates/` | Experiments on RoboTwin tasks |
| [docs/scale001/m10/ddce/](docs/scale001/m10/ddce) | DDCE code and reports; start with the [component list](docs/scale001/m10/ddce/DDCE_COMPONENTS.md) |
| `docs/` | Findings, and result files for the early stages |

Only `src/robot_agent/` is meant as a library. The other scripts are the experiments as they were run. Many need a simulator, model weights, a GPU or a paid API, and expect the original machine's folder layout.

## Limits of this copy

- **Later raw evidence is not included.** Reports may link to records that are not here, so not every number can be checked from this repository alone.
- **Paths were changed.** Personal home folders in the newly added files read `/home/user`. Those files no longer match hashes recorded in the reports.
- **Model weights and simulator assets** are not included.

## License

[MIT](LICENSE). See [THIRD_PARTY.md](THIRD_PARTY.md) for borrowed code.
