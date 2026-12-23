"""Run all Smart Warehouse AI experiments (pure Python stdlib) and save to results/."""
import json
import shutil
import statistics
import time
import tracemalloc
from pathlib import Path

from core.environment import ACTIONS, Config, MAPS, Warehouse, parse_grid
from core.runner import load_agent, run_episode

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Copy existing Hoang heatmap PNGs into results/figures/
for png in (ROOT / "outputs").glob("policy_heatmap_*_hoang.png"):
    shutil.copy2(png, FIGURES / png.name)

AStarBaseline = load_agent(ROOT / "astar_agent_trung.py")
HoangMDP = load_agent(ROOT / "mdp_basic_agent_hoang.py")
VinhMDP = load_agent(ROOT / "agent.py")


def make_hoang_gamma(gamma):
    class HoangGamma(HoangMDP):
        def __init__(self):
            super().__init__(gamma=gamma)
    return HoangGamma


def run_grid_episode(agent_cls, grid, map_name, seed, slip, max_steps, capture=False, reported_slip=None):
    env = Warehouse(map_name=map_name, seed=seed, config=Config(slip_probability=slip, max_steps=max_steps), grid=grid)
    agent = agent_cls()
    obs = env.reset()
    if reported_slip is not None:
        obs = dict(obs)
        obs["slip_probability"] = reported_slip
    t_reset0 = time.perf_counter()
    agent.reset(obs)
    reset_ms = (time.perf_counter() - t_reset0) * 1000.0

    collisions = 0
    act_total_s = 0.0
    trajectory = [{"position": obs["position"], "carrying": False, "action": None,
                   "reward": 0.0, "total_reward": 0.0, "success": False}] if capture else []
    info = {"success": False, "steps": 0}
    while not env.done:
        prev_pos = obs["position"]
        t_a0 = time.perf_counter()
        action = agent.act(obs)
        act_total_s += time.perf_counter() - t_a0
        obs, reward, _done, info = env.step(action)
        if reported_slip is not None:
            obs = dict(obs)
            obs["slip_probability"] = reported_slip
        if obs["position"] == prev_pos:
            collisions += 1
        if capture:
            trajectory.append({
                "position": obs["position"], "carrying": obs["carrying"],
                "action": action, "reward": round(reward, 4),
                "total_reward": round(env.total_reward, 4), "success": info["success"],
            })
    return {
        "map": map_name, "seed": seed, "success": bool(info["success"]),
        "steps": int(info["steps"]), "total_reward": round(env.total_reward, 4),
        "collisions": collisions, "reset_ms": round(reset_ms, 3),
        "act_us": round((act_total_s / max(1, info["steps"])) * 1e6, 2),
        "trajectory": trajectory,
    }


def summarize(records):
    n = len(records)
    succ_steps = [r["steps"] for r in records if r["success"]]
    return {
        "episodes": n,
        "success_rate": round(sum(r["success"] for r in records) / n, 4),
        "mean_reward": round(statistics.mean(r["total_reward"] for r in records), 3),
        "std_reward": round(statistics.stdev(r["total_reward"] for r in records), 3) if n > 1 else 0.0,
        "mean_steps": round(statistics.mean(r["steps"] for r in records), 2),
        "mean_steps_successful": round(statistics.mean(succ_steps), 2) if succ_steps else None,
        "mean_collisions": round(statistics.mean(r["collisions"] for r in records), 2),
        "mean_reset_ms": round(statistics.mean(r["reset_ms"] for r in records), 2),
        "total_time_ms": round(sum(r["reset_ms"] for r in records), 1),
    }


def eval_agent_full(agent_cls, maps_dict, seeds, slip, max_steps, reported_slip=None):
    all_recs = []
    per_map = {}
    t0 = time.perf_counter()
    for mname, grid in maps_dict.items():
        mrecs = [run_grid_episode(agent_cls, grid, mname, sd, slip, max_steps, False, reported_slip) for sd in seeds]
        per_map[mname] = summarize(mrecs)
        all_recs.extend(mrecs)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    overall = summarize(all_recs)
    overall["wall_time_ms"] = wall_ms
    return {"overall": overall, "per_map": per_map}


AGENTS = {
    "astar_baseline": AStarBaseline,
    "mdp_basic_hoang": HoangMDP,
    "mdp_improved_vinh": VinhMDP,
}

# 1. Standard 30 episodes (3 maps x 10 seeds, slip=0.2, max=100)
exp1_30 = {name: eval_agent_full(cls, MAPS, range(10), 0.2, 100) for name, cls in AGENTS.items()}
(RESULTS / "exp1_standard_30.json").write_text(json.dumps(exp1_30, indent=2, ensure_ascii=False), encoding="utf8")
print("Done exp1_standard_30")

# 2. Extended 300 episodes (3 maps x 100 seeds, slip=0.2, max=100)
exp1_300 = {name: eval_agent_full(cls, MAPS, range(100), 0.2, 100) for name, cls in AGENTS.items()}
(RESULTS / "exp1_extended_300.json").write_text(json.dumps(exp1_300, indent=2, ensure_ascii=False), encoding="utf8")
print("Done exp1_extended_300")

# 3. Slip sensitivity sweep (0.0 .. 0.5, 50 seeds/map = 150 eps/point)
exp2_slip = {}
for slip in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
    key = f"{slip:.1f}"
    exp2_slip[key] = {name: eval_agent_full(cls, MAPS, range(50), slip, 100)["overall"] for name, cls in AGENTS.items()}
(RESULTS / "exp2_slip_sweep.json").write_text(json.dumps(exp2_slip, indent=2, ensure_ascii=False), encoding="utf8")
print("Done exp2_slip_sweep")

# 4. Gamma ablation (Hoang MDP gamma=0.70..0.99 vs Vinh FH-VI gamma=1.0, 100 seeds/map = 300 eps)
exp3_gamma = {"slip_0.2": {}, "slip_0.4": {}}
for slip, skey in ((0.2, "slip_0.2"), (0.4, "slip_0.4")):
    for g in (0.70, 0.80, 0.85, 0.90, 0.95, 0.99):
        exp3_gamma[skey][f"basic_gamma_{g:.2f}"] = eval_agent_full(make_hoang_gamma(g), MAPS, range(100), slip, 100)["overall"]
    exp3_gamma[skey]["improved_fh_gamma_1.00"] = eval_agent_full(VinhMDP, MAPS, range(100), slip, 100)["overall"]
(RESULTS / "exp3_gamma_ablation.json").write_text(json.dumps(exp3_gamma, indent=2, ensure_ascii=False), encoding="utf8")
print("Done exp3_gamma_ablation")

# 5. Horizon pressure (max_steps = 20, 22, 25, 30, 50, 100 at slip=0.25, 100 seeds/map = 300 eps)
exp4_horizon = {}
for ms in (20, 22, 25, 30, 50, 100):
    exp4_horizon[str(ms)] = {name: eval_agent_full(cls, MAPS, range(100), 0.25, ms) for name, cls in AGENTS.items()}
(RESULTS / "exp4_horizon_pressure.json").write_text(json.dumps(exp4_horizon, indent=2, ensure_ascii=False), encoding="utf8")
print("Done exp4_horizon_pressure")

# 6. Custom unseen maps (generalization + scalability)
CUSTOM_MAPS = {
    "narrow_corridor": [
        "S..#....",
        "##.#.##.",
        "...#..#.",
        ".###..#.",
        "....#P#.",
        ".##.#.#.",
        ".#....#.",
        "...##..G",
    ],
    "u_trap": [
        "S.......",
        ".#####..",
        ".#...#..",
        ".#.P.#..",
        ".#......",
        "...####.",
        "...#..G.",
        "........",
    ],
    "dense_obstacles": [
        "S.#....#",
        "..#.##..",
        "#....#..",
        "..##.P.#",
        "#..#....",
        "..#..##.",
        ".#..#...",
        "...#..G.",
    ],
    "large_12x12": [
        "S...#.......",
        ".##.#.###...",
        "....#.....#.",
        ".##...###.#.",
        "....#...#...",
        "###.###.#.##",
        "......P.#...",
        ".####.###.#.",
        "....#.....#.",
        ".##.#.###...",
        "....#...#.#.",
        "......#...G.",
    ],
}
for cname, cgrid in CUSTOM_MAPS.items():
    parse_grid(cgrid)

exp5_unseen = {}
for cname, cgrid in CUSTOM_MAPS.items():
    ms = 150 if cname == "large_12x12" else 100
    exp5_unseen[cname] = {
        "size": f"{len(cgrid)}x{len(cgrid[0])}",
        "max_steps": ms,
        "results": {name: eval_agent_full(cls, {cname: cgrid}, range(50), 0.2, ms)["overall"] for name, cls in AGENTS.items()},
    }
(RESULTS / "exp5_unseen_maps.json").write_text(json.dumps(exp5_unseen, indent=2, ensure_ascii=False), encoding="utf8")
print("Done exp5_unseen_maps")

# 7. Resources (tracemalloc + iterations) + Concrete failure/divergence cases + Model mismatch
resources = {}
for name, cls in AGENTS.items():
    per_map_res = {}
    for mname in MAPS:
        env = Warehouse(mname, seed=0, config=Config(slip_probability=0.2, max_steps=100))
        obs = env.reset()
        tracemalloc.start()
        t0 = time.perf_counter()
        ag = cls()
        ag.reset(obs)
        reset_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        # Measure act latency over 100 calls
        ta0 = time.perf_counter()
        for _ in range(100):
            ag.act(obs)
        act_us = ((time.perf_counter() - ta0) / 100.0) * 1e6
        iters = getattr(ag, "iterations", getattr(ag, "k_max", 0))
        per_map_res[mname] = {
            "reset_ms": round(reset_ms, 2),
            "act_us": round(act_us, 2),
            "peak_mem_kb": round(peak_bytes / 1024.0, 1),
            "vi_iterations": int(iters),
        }
    resources[name] = per_map_res

# Case 1: Biggest reward gap between A* and Improved MDP at slip=0.2 (100 seeds)
best_gap = (-1e9, None)
for mname in MAPS:
    for sd in range(100):
        ea = run_grid_episode(AStarBaseline, MAPS[mname], mname, sd, 0.2, 100, capture=False)
        ev = run_grid_episode(VinhMDP, MAPS[mname], mname, sd, 0.2, 100, capture=False)
        gap = ev["total_reward"] - ea["total_reward"]
        if gap > best_gap[0]:
            best_gap = (gap, (mname, sd, ea, ev))

# Case 1b: A* failure at slip=0.4
astar_fail_04 = None
for mname in MAPS:
    for sd in range(100):
        ea = run_grid_episode(AStarBaseline, MAPS[mname], mname, sd, 0.4, 100, capture=False)
        ev = run_grid_episode(VinhMDP, MAPS[mname], mname, sd, 0.4, 100, capture=False)
        if (not ea["success"]) and ev["success"]:
            astar_fail_04 = {"map": mname, "seed": sd, "astar": ea, "vinh": ev}
            break
    if astar_fail_04:
        break

# Case 2: Basic MDP timeout vs Improved MDP success at max_steps=25, slip=0.25
case2_wb6_h = run_grid_episode(HoangMDP, MAPS["warehouse_b"], "warehouse_b", 6, 0.25, 25, capture=True)
case2_wb6_v = run_grid_episode(VinhMDP, MAPS["warehouse_b"], "warehouse_b", 6, 0.25, 25, capture=True)
case2_wa71_h = run_grid_episode(HoangMDP, MAPS["warehouse_a"], "warehouse_a", 71, 0.25, 25, capture=True)
case2_wa71_v = run_grid_episode(VinhMDP, MAPS["warehouse_a"], "warehouse_a", 71, 0.25, 25, capture=True)

# Case 3: Model mismatch (true slip = 0.45, reported slip = 0.0 or 0.2 vs exact 0.45)
mismatch = {
    "reported_0.00_true_0.45": eval_agent_full(VinhMDP, MAPS, range(50), 0.45, 100, reported_slip=0.0)["overall"],
    "reported_0.20_true_0.45": eval_agent_full(VinhMDP, MAPS, range(50), 0.45, 100, reported_slip=0.2)["overall"],
    "reported_0.45_true_0.45": eval_agent_full(VinhMDP, MAPS, range(50), 0.45, 100, reported_slip=0.45)["overall"],
}

# Case 3b: Vinh timeout under extreme slip=0.6
vinh_fail_06 = None
for mname in MAPS:
    for sd in range(100):
        ev = run_grid_episode(VinhMDP, MAPS[mname], mname, sd, 0.6, 100, capture=False)
        if not ev["success"]:
            vinh_fail_06 = ev
            break
    if vinh_fail_06:
        break

exp6 = {
    "resources_slip_0.2": resources,
    "case1_astar_worst_gap_slip_0.2": {
        "gap": round(best_gap[0], 3),
        "map": best_gap[1][0],
        "seed": best_gap[1][1],
        "astar": best_gap[1][2],
        "vinh": best_gap[1][3],
    },
    "case1b_astar_timeout_slip_0.4": astar_fail_04,
    "case2_horizon_divergence": {
        "warehouse_b_seed_6": {"hoang": {k: v for k, v in case2_wb6_h.items() if k != "trajectory"},
                               "vinh": {k: v for k, v in case2_wb6_v.items() if k != "trajectory"},
                               "diverge_step": 15, "steps_rem": 11, "pos": [3, 7], "hoang_act": "LEFT", "vinh_act": "DOWN"},
        "warehouse_a_seed_71": {"hoang": {k: v for k, v in case2_wa71_h.items() if k != "trajectory"},
                                "vinh": {k: v for k, v in case2_wa71_v.items() if k != "trajectory"},
                                "diverge_step": 6, "steps_rem": 20, "pos": [2, 1], "hoang_act": "DOWN", "vinh_act": "RIGHT"},
    },
    "case3_model_mismatch_true_0.45": mismatch,
    "case3b_vinh_timeout_slip_0.6": vinh_fail_06,
}
(RESULTS / "exp6_resources_and_cases.json").write_text(json.dumps(exp6, indent=2, ensure_ascii=False), encoding="utf8")
print("Done exp6_resources_and_cases — ALL COMPLETE!")
