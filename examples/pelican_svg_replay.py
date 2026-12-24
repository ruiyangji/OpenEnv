"""Replay saved SVGs or raw model replies with the deterministic local scorer.

From the repo root, install the environment's CPU renderer and run:

    uv sync
    uv pip install 'resvg-py==0.3.3' pillow numpy
    PYTHONPATH=src:envs uv run --no-sync python examples/pelican_svg_replay.py \
        envs/pelican_svg_env/fixtures/*.svg

Pass outputs from two runs to compare scoring components. This calls the
same environment as online evals but always disables the vision judge. Scores
are for debugging the deterministic scorer, not for ranking model quality.
"""

import argparse
import json
from pathlib import Path

from pelican_svg_env import PelicanSvgAction
from pelican_svg_env.server.pelican_svg_environment import PelicanSvgEnvironment


def replay(paths: list[Path], task_id: str) -> list[dict]:
    env = PelicanSvgEnvironment(enable_judge=False)
    rows = []
    for path in paths:
        env.reset(task_id=task_id)
        observation = env.step(
            PelicanSvgAction(response=path.read_text(encoding="utf-8"))
        )
        rows.append(
            {
                "file": str(path),
                "task_id": observation.task_id,
                "reward": observation.reward,
                "gate_passed": observation.gate_passed,
                "violations": observation.violations,
                "structure_score": observation.structure_score,
                "semantic_score": observation.semantic_score,
                "judged": observation.judged,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="SVGs or raw reply files.")
    parser.add_argument("--task", default="pelican_bicycle")
    args = parser.parse_args()
    try:
        results = replay(args.inputs, args.task)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
