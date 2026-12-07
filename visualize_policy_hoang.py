"""Trực quan hóa Policy Arrows & Value Heatmap + Khảo sát độ nhạy gamma & max_steps — Hoàng (Thành viên B).

Chạy từ thư mục gốc dự án:
    python visualize_policy_hoang.py
"""

import os
import sys
import inspect

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = HERE if os.path.isdir(os.path.join(HERE, 'core')) else os.path.dirname(HERE)
for path in (HERE, ROOT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import core.environment as env_mod

try:
    from mdp_basic_agent_hoang import Agent
except ImportError:
    from experiments.mdp_basic_agent_hoang import Agent

ARROW_MAP = {'UP': '↑', 'RIGHT': '→', 'DOWN': '↓', 'LEFT': '←'}
VEC_MAP = {'UP': (0, -0.32), 'RIGHT': (0.32, 0), 'DOWN': (0, 0.32), 'LEFT': (-0.32, 0)}


def make_env(map_name, slip=0.2, max_steps=100, seed=0):
    """Khởi tạo Warehouse tương thích với chữ ký hàm của core/environment.py."""
    Warehouse = env_mod.Warehouse
    maps_dict = getattr(env_mod, 'MAPS', None)
    sig = inspect.signature(Warehouse.__init__)
    params = list(sig.parameters.keys())

    kwargs = {}
    if 'slip_probability' in params:
        kwargs['slip_probability'] = slip
    elif 'slip' in params:
        kwargs['slip'] = slip
    if 'max_steps' in params:
        kwargs['max_steps'] = max_steps

    if 'map_name' in params:
        env = Warehouse(map_name=map_name, **kwargs)
    elif 'grid' in params and maps_dict and map_name in maps_dict:
        env = Warehouse(grid=maps_dict[map_name], **kwargs)
    else:
        arg = maps_dict[map_name] if (maps_dict and map_name in maps_dict) else map_name
        env = Warehouse(arg, **kwargs)

    try:
        obs = env.reset(seed=seed)
    except TypeError:
        obs = env.reset()
    return env, obs


def get_map_names():
    maps_dict = getattr(env_mod, 'MAPS', None)
    if isinstance(maps_dict, dict) and maps_dict:
        return list(maps_dict.keys())
    return ['warehouse_a', 'warehouse_b', 'warehouse_c']


def render_ascii_and_png(map_name, agent, out_dir):
    """In lưới mũi tên ra Terminal và xuất PNG Heatmap + Policy Arrows."""
    grid = agent.grid
    h, w = agent.height, agent.width
    print(f"\n=== BẢN ĐỒ: {map_name} (Hội tụ sau {agent.iterations} vòng lặp) ===")

    for cargo, stage_title in ((False, "Giai đoạn 1: Chưa có hàng (Tìm P)"),
                               (True, "Giai đoạn 2: Đã cầm hàng (Về G)")):
        print(f"\n[{stage_title}]")
        for r in range(h):
            row_str = []
            for c in range(w):
                if grid[r][c] == '#':
                    row_str.append("  #  ")
                elif not cargo and (r, c) == agent.pickup:
                    act = agent.policy.get((r, c, cargo), 'P')
                    row_str.append(f" P({ARROW_MAP.get(act, '*')}) ")
                elif cargo and (r, c) == agent.goal:
                    row_str.append(" [G] ")
                else:
                    act = agent.policy.get((r, c, cargo), '?')
                    row_str.append(f"  {ARROW_MAP.get(act, '?')}  ")
            print("".join(row_str))

    try:
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
        stages = [
            (False, f"{map_name} — Giai đoạn 1 (Tìm P)"),
            (True, f"{map_name} — Giai đoạn 2 (Về G)"),
        ]
        for ax, (cargo, title) in zip(axes, stages):
            val_mat = np.full((h, w), np.nan)
            for r in range(h):
                for c in range(w):
                    if grid[r][c] != '#':
                        val_mat[r, c] = agent.values.get((r, c, cargo), 0.0)

            cmap = plt.get_cmap('YlGnBu').copy()
            cmap.set_bad(color='#2b2b2b')
            im = ax.imshow(val_mat, cmap=cmap)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            for r in range(h):
                for c in range(w):
                    if grid[r][c] == '#':
                        ax.text(c, r, '#', ha='center', va='center', color='white', fontweight='bold')
                        continue
                    v = val_mat[r, c]
                    ax.text(c, r + 0.30, f"{v:.1f}", ha='center', va='center', fontsize=7, color='black')

                    if (r, c) == agent.pickup:
                        ax.text(c, r - 0.25, 'P', ha='center', va='center', fontsize=8, fontweight='bold', color='darkred')
                    if (r, c) == agent.goal:
                        ax.text(c, r - 0.25, 'G', ha='center', va='center', fontsize=8, fontweight='bold', color='darkgreen')

                    if cargo and (r, c) == agent.goal:
                        continue
                    act = agent.policy.get((r, c, cargo))
                    if act in VEC_MAP:
                        dx, dy = VEC_MAP[act]
                        ax.arrow(c - dx * 0.4, r - dy * 0.4, dx, dy,
                                 head_width=0.18, head_length=0.18, fc='#d62728', ec='#d62728')

            ax.set_title(title, fontsize=11)
            ax.set_xticks(range(w))
            ax.set_yticks(range(h))

        plt.tight_layout()
        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, f"policy_heatmap_{map_name}_hoang.png")
        plt.savefig(save_path, dpi=180)
        plt.close(fig)
        print(f"-> Đã lưu ảnh trực quan tại: {save_path}")
    except ImportError:
        print("-> Chưa cài matplotlib (chạy 'pip install matplotlib' nếu muốn xuất file PNG).")


def run_episode(map_name, gamma=0.99, slip=0.2, max_steps=100, seed=0):
    env, obs = make_env(map_name, slip=slip, max_steps=max_steps, seed=seed)
    agent = Agent(gamma=gamma)
    agent.reset(obs)

    total_reward = 0.0
    steps = 0
    done = False
    info = {}
    while not done and steps < max_steps:
        action = agent.act(obs)
        step_out = env.step(action)
        if len(step_out) == 4:
            obs, reward, done, info = step_out
        else:
            obs, reward, terminated, truncated, info = step_out
            done = terminated or truncated
        total_reward += reward
        steps += 1

    success = bool(obs.get('carrying') and tuple(obs.get('position', ())) == tuple(obs.get('goal', ())))
    if isinstance(info, dict) and 'success' in info:
        success = bool(info['success'])
    return success, total_reward, steps, agent.iterations


def run_sensitivity_experiments(map_names, seeds=30):
    print("\n================ KHẢO SÁT ĐỘ NHẠY GAMMA (slip=0.2, max_steps=100) ================")
    print(f"{'Gamma':<10} | {'Vòng lặp TB':<13} | {'Success (%)':<13} | {'Mean Reward':<13} | {'Mean Steps':<11}")
    print("-" * 70)
    for gamma in (0.90, 0.95, 0.99, 0.999):
        succ_list, rew_list, step_list, iter_list = [], [], [], []
        for m in map_names:
            for s in range(seeds):
                ok, rew, st, it = run_episode(m, gamma=gamma, slip=0.2, max_steps=100, seed=s)
                succ_list.append(100.0 if ok else 0.0)
                rew_list.append(rew)
                step_list.append(st)
                iter_list.append(it)
        print(f"{gamma:<10.3f} | {sum(iter_list)/len(iter_list):<13.1f} | "
              f"{sum(succ_list)/len(succ_list):<13.1f} | "
              f"{sum(rew_list)/len(rew_list):<13.3f} | "
              f"{sum(step_list)/len(step_list):<11.2f}")

    print("\n================ KHẢO SÁT ĐỘ NHẠY MAX_STEPS (gamma=0.99, slip=0.2) ================")
    print(f"{'Max Steps':<10} | {'Success (%)':<13} | {'Mean Reward':<13} | {'Mean Steps':<11}")
    print("-" * 55)
    for ms in (20, 30, 50, 100):
        succ_list, rew_list, step_list = [], [], []
        for m in map_names:
            for s in range(seeds):
                ok, rew, st, _ = run_episode(m, gamma=0.99, slip=0.2, max_steps=ms, seed=s)
                succ_list.append(100.0 if ok else 0.0)
                rew_list.append(rew)
                step_list.append(st)
        print(f"{ms:<10d} | {sum(succ_list)/len(succ_list):<13.1f} | "
              f"{sum(rew_list)/len(rew_list):<13.3f} | "
              f"{sum(step_list)/len(step_list):<11.2f}")


if __name__ == '__main__':
    maps = get_map_names()
    out_dir = os.path.join(HERE, 'outputs')
    for m in maps:
        _, obs = make_env(m, slip=0.2, max_steps=100, seed=0)
        ag = Agent(gamma=0.99)
        ag.reset(obs)
        render_ascii_and_png(m, ag, out_dir)

    run_sensitivity_experiments(maps, seeds=30)