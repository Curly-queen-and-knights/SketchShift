"""Run locally with a trusted checkpoint."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import torch
from dataset import tensor
from models import build
from prepare import decode


class Desk(BaseHTTPRequestHandler):
    def reply(self, body, mime='text/plain'):
        self.send_response(200)
        self.send_header('Content-Type', mime+'; charset=utf-8')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != '/':
            return self.send_error(404)
        self.reply(Path('pad.html').read_bytes(), 'text/html')

    @torch.inference_mode()
    def do_POST(self):
        if self.path != '/predict':
            return self.send_error(404)
        try:
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n <= 750000:
                raise ValueError()
            im = decode(self.rfile.read(n).decode())
        except (ValueError, OSError, IndexError):
            return self.send_error(400)
        p = model(tensor(im).unsqueeze(0)).softmax(1)[0]
        ranked = sorted(zip(p.tolist(), ck['labels']), reverse=True)
        self.reply('\n'.join(f'{label}  {v:.1%}' for v, label in ranked).encode())


if __name__ == '__main__':
    ck = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
    model = build(ck['model'])
    model.load_state_dict(ck['state'])
    model.eval()
    print('Open http://127.0.0.1:8765/   Ctrl+C stops the server.', flush=True)
    HTTPServer(('127.0.0.1', 8765), Desk).serve_forever()
