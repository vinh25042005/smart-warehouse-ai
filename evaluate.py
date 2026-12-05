"""CLI: python evaluate.py --agent agent.py --seeds 10 --slip 0.2"""
import argparse
import json
from pathlib import Path
from core.runner import evaluate, load_agent
from core.environment import MAPS


def main():
    p = argparse.ArgumentParser(description='Smart Warehouse: evaluate any Agent() implementation')
    p.add_argument('--agent', default='agent.py', help='Path to a trusted agent.py')
    p.add_argument('--seeds', type=int, default=10, help='Number of seeds PER MAP')
    p.add_argument('--slip', type=float, default=0.20)
    p.add_argument('--maps', nargs='+', choices=tuple(MAPS), default=list(MAPS))
    p.add_argument('--output', default='', help='Optional path for JSON report')
    args = p.parse_args()
    if not 0 <= args.slip <= 1 or args.seeds < 1:
        p.error('Require 0 <= slip <= 1 and seeds >= 1')
    result = evaluate(load_agent(args.agent), maps=args.maps, seeds=range(args.seeds),
                      slip_probability=args.slip)
    print(f"{result['episodes']} episodes | success={result['success_rate']*100:.1f}% | "
          f"mean_reward={result['mean_reward']:.3f} | mean_steps={result['mean_steps']:.2f} | "
          f"mean_steps_successful={result['mean_steps_successful']}")
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
        print('Saved:', output)


if __name__ == '__main__':
    main()
