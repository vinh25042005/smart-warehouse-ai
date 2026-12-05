"""Local visualization and evaluation (trusted agent only; NOT sandboxed)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.environment import MAPS
from core.runner import evaluate, load_agent, run_episode


class Handler(BaseHTTPRequestHandler):
    agent_file = ROOT / 'agent.py'

    def send_json(self, obj, status=200):
        content = json.dumps(obj, ensure_ascii=False).encode('utf8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/':
            content = (ROOT / 'web' / 'index.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        elif path == '/api/config':
            self.send_json({'maps': MAPS, 'agent_file': str(self.agent_file)})
        else:
            self.send_json({'error': 'Not found'}, 404)

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length > 10_000 or length < 1:
                raise ValueError('Invalid request size')
            payload = json.loads(self.rfile.read(length))
            map_name = payload.get('map', 'warehouse_a')
            seed = int(payload.get('seed', 0))
            slip = float(payload.get('slip', 0.20))
            if map_name != 'all' and map_name not in MAPS:
                raise ValueError('Unknown map')
            if not (0 <= slip <= 1) or not (0 <= seed < 10000000):
                raise ValueError('Invalid simulation parameters')
            route = urlparse(self.path).path
            if route not in ('/api/run', '/api/evaluate'):
                return self.send_json({'error': 'Not found'}, 404)
            agent_cls = load_agent(self.agent_file)
            if route == '/api/run':
                if map_name == 'all':
                    raise ValueError('Choose a single map to visualize an episode')
                result = run_episode(agent_cls, map_name=map_name, seed=seed,
                                     slip_probability=slip, capture=True)
            else:
                count = int(payload.get('seeds', 10))
                if not 1 <= count <= 50:
                    raise ValueError('Number of seeds must be 1..50')
                selected_maps = list(MAPS) if map_name == 'all' else [map_name]
                result = evaluate(agent_cls, maps=selected_maps, seeds=range(count),
                                  slip_probability=slip)
            self.send_json(result)
        except Exception as exc:
            self.send_json({'error': f'{type(exc).__name__}: {exc}'}, 400)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--agent', default=str(ROOT / 'agent.py'), help='Trusted local agent file')
    args = p.parse_args()
    Handler.agent_file = Path(args.agent).resolve()
    if not Handler.agent_file.is_file():
        p.error(f'Agent not found: {Handler.agent_file}')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Local UI: http://127.0.0.1:{args.port} | agent={Handler.agent_file}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
