"""Probe 4: test run, run once.

Run:  python -m experiments.middle_test
"""
import csv
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

from src.astar import astar
from src.astar_agent import run_astar_episode
from src.drone_env import DroneNavEnv
from src.evaluate import fly_dqn, route_efficiency, split_seeds

SIZE = 16
MAX_STEPS = 400
flights_file = Path("results/09_middle16/middle_test_flights.csv")
summary_file = Path("results/09_middle16/middle_test_summary.csv")
if flights_file.exists() or summary_file.exists():
    sys.exit("The probe 4 test has already been run. It is run once.")

maps = split_seeds("middle_test")
shortest = {}
for seed in maps:
    env = DroneNavEnv(size=SIZE, max_steps=MAX_STEPS)
    env.reset(options={"map_seed": seed})
    shortest[seed] = astar(env.grid, env.start, env.goal)

rows = []
env = DroneNavEnv(size=SIZE, max_steps=MAX_STEPS)
for seed in maps:
    f = run_astar_episode(env, seed)
    flight = {"ending": f["ending"], "steps": f["moves"]}
    rows.append({"drone": "A*", "train_seed": "", "map_seed": seed, "ending": f["ending"], "moves": f["moves"],
                 "efficiency": route_efficiency(flight, shortest[seed])})
for prefix, vision, name in [("middle16", "plus", "M1 plus"), ("middle16", "diamond", "M2 diamond"),
                             ("reward16", "plus", "R1 plus"), ("reward16", "diamond", "R2 diamond"),
                             ("buffer16", "plus", "B1 plus"), ("buffer16", "diamond", "B2 diamond")]:
    env = DroneNavEnv(size=SIZE, max_steps=MAX_STEPS, include_last_move=True, vision=vision)
    for s in range(3):
        model = DQN.load(f"results/models/{prefix}_{vision}_seed{s}/dqn_5000000_steps.zip")
        for seed in maps:
            f = fly_dqn(env, model, seed)
            rows.append({"drone": name, "train_seed": s, "map_seed": seed, "ending": f["ending"], "moves": f["steps"],
                         "efficiency": route_efficiency(f, shortest[seed])})

with open(flights_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

summary = []
for key in sorted({(r["drone"], str(r["train_seed"])) for r in rows}):
    group = [r for r in rows if (r["drone"], str(r["train_seed"])) == key]
    goals = []
    for flight in group:
        if flight["ending"] == "goal":
            goals.append(flight)
    n = len(group)
    summary.append({"drone": key[0], "train_seed": key[1], "n": n, "success_%": round(100 * len(goals) / n, 1),
                    "crash_%": round(100 * sum(r["ending"] == "collision" for r in group) / n, 1),
                    "timeout_%": round(100 * sum(r["ending"] == "timeout" for r in group) / n, 1),
                    "moves_on_successes": round(float(np.mean([r["moves"] for r in goals])), 2) if goals else "",
                    "efficiency_on_successes": round(float(np.mean([r["efficiency"] for r in goals])), 3) if goals else ""})
with open(summary_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    writer.writeheader()
    writer.writerows(summary)
print("saved", flights_file, "and", summary_file)
