"""Evaluate a trained run.

    python scripts/eval.py runs/pusht
    python scripts/eval.py runs/pusht --no-mpc     latents only, a few seconds
    python scripts/eval.py runs/pusht eval.mpc.cost=mean --name cost_mean

Settings come from the `eval` section of the run's config.yaml. Values given after the folder replace them:
this tries other planning settings on the same checkpoint. Give such a variant a --name: its planning results
go to <run>/metrics_<name>.json, next to the settings used, and metrics.json is left alone.

Writes <run>/metrics.json :
    latents   std, effective rank, and state errors [agent px, block px, angle deg] read from the latents
    mpc       for each planner and each seed: success (0/1) and final block distance (px) of every task
Results already in metrics.json are kept, so an interrupted evaluation can be launched again as is.
"""
import argparse
import json
import os

from jepa_wm.config import default_device, load_config
from jepa_wm.evaluation import evaluate_latents, run_mpc
from jepa_wm.planners import make_planner
from jepa_wm.runs import load_run


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="folder of a trained run, e.g. runs/pusht")
    parser.add_argument("overrides", nargs="*", help="values to replace, e.g. eval.mpc.cost=mean")
    parser.add_argument("--name", help="name of a variant: results go to metrics_<name>.json")
    parser.add_argument("--no-mpc", action="store_true", help="skip planning in the simulator")
    parser.add_argument("--overwrite", action="store_true", help="recompute what metrics.json already holds")
    args = parser.parse_args()
    if args.overrides and not args.name:
        parser.error("give a --name to an evaluation with replaced values, so that metrics.json keeps its meaning")

    path = os.path.join(args.run, f"metrics_{args.name}.json" if args.name else "metrics.json")
    metrics = {}
    if os.path.exists(path) and not args.overwrite:
        metrics = json.load(open(path))

    def save():
        with open(path, "w") as f:
            json.dump(metrics, f, indent=1)

    cfg, encoder, predictor, train, test = load_run(args.run, default_device())
    e = load_config(os.path.join(args.run, "config.yaml"), args.overrides).eval

    if args.name:
        metrics["settings"] = dict(e.mpc)  # the latents do not depend on the planning settings: not recomputed
    elif "latents" not in metrics:
        metrics["latents"] = evaluate_latents(encoder, predictor, train, test, e.latents.n, e.latents.n_ref)
        save()

    if not args.no_mpc:
        m = e.mpc
        mpc = metrics.setdefault("mpc", {})
        for name, settings in m.planners.items():
            planner = make_planner(name, test, **settings)
            for seed in m.seeds:
                if str(seed) in mpc.get(name, {}):
                    continue
                success, distance = run_mpc(encoder, predictor, planner, test, n_tasks=m.n_tasks, budget=m.budget,
                                            n_exec=m.n_exec, goal_offset=m.goal_offset, cost=m.cost, seed=seed)
                mpc.setdefault(name, {})[str(seed)] = {"success": success.astype(int).tolist(),
                                                       "distance": distance.round(2).tolist()}
                save()
                print(f"{name:16s} seed {seed} | success {100 * success.mean():3.0f} % | "
                      f"mean distance {distance.mean():5.1f} px", flush=True)

    print("saved :", path)


if __name__ == "__main__":
    main()
