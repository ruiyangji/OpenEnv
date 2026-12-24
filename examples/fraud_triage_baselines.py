"""Compare CPU-only baselines on identical seeded synthetic transaction streams.

Start the environment locally (no Docker or credentials required):

    PYTHONPATH=src:envs uv run python -m fraud_triage_env.server.app

Then run the paired evaluation:

    PYTHONPATH=src:envs uv run python examples/fraud_triage_baselines.py

Policies see only the current observation. Labels are never used to decide;
confusion counts come from aggregate environment state after each episode.
These results describe this synthetic generator, not real payment traffic.
"""

import argparse
import json
from statistics import fmean

from fraud_triage_env import FraudTriageAction, FraudTriageEnv, TriageDecision
from fraud_triage_env.models import FraudTriageObservation


def flag_on_signals(observation: FraudTriageObservation) -> TriageDecision:
    if observation.amount_zscore > 2.5 or (
        observation.is_new_device and observation.is_new_merchant
    ):
        return TriageDecision.FLAG
    return TriageDecision.APPROVE


def evaluate(client, seeds: range) -> dict:
    policies = {
        "always_approve": lambda _: TriageDecision.APPROVE,
        "always_flag": lambda _: TriageDecision.FLAG,
        "flag_on_signals": flag_on_signals,
    }
    summaries = {}
    for name, policy in policies.items():
        totals = dict.fromkeys(
            ("true_positives", "false_positives", "true_negatives", "false_negatives"),
            0,
        )
        mean_rewards = []
        for seed in seeds:
            result = client.reset(seed=seed)
            while not result.done:
                result = client.step(
                    FraudTriageAction(decision=policy(result.observation))
                )
            state = client.state()
            mean_rewards.append(state.cumulative_reward / state.step_count)
            for key in totals:
                totals[key] += getattr(state, key)
        summaries[name] = {
            "mean_reward_per_transaction": round(fmean(mean_rewards), 6),
            "transactions": sum(totals.values()),
            **totals,
        }
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    seeds = range(args.first_seed, args.first_seed + args.episodes)
    with FraudTriageEnv(base_url=args.base_url).sync() as client:
        summaries = evaluate(client, seeds)
    print(
        json.dumps(
            {"first_seed": seeds.start, "episodes": len(seeds), "policies": summaries},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
