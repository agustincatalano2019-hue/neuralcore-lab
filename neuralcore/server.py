"""Local development HTTP API. Not a public multi-tenant service."""
import argparse,json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from .jobs import Queue
from .train import Config
ROOT=Path(__file__).resolve().parent.parent
def handler(queue):
    class Handler(BaseHTTPRequestHandler):
        def send(self,status,data,kind="application/json"):
            body=json.dumps(data).encode() if kind=="application/json" else data
            self.send_response(status);self.send_header("Content-Type",kind);self.send_header("Content-Length",str(len(body)))
            self.send_header("X-Content-Type-Options","nosniff");self.send_header("Cache-Control","no-store")
            self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=self.path.split("?")[0]
            if path=="/":return self.send(200,(ROOT/"web/index.html").read_bytes(),"text/html; charset=utf-8")
            if path=="/api/jobs":return self.send(200,queue.list())
            if path=="/api/benchmark":
                f=ROOT/"results/benchmark.json"
                return self.send(200,json.loads(f.read_text()) if f.exists() else {})
            if path.startswith("/api/jobs/"):
                row=queue.get(path.split("/")[-1]);return self.send(200 if row else 404,row or {"error":"not found"})
            return self.send(404,{"error":"not found"})
        def do_POST(self):
            try:
                if self.headers.get("Content-Type","").split(";")[0]!="application/json":raise ValueError("JSON required")
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=4096:raise ValueError("invalid request size")
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):raise ValueError("object required")
                if self.path=="/api/jobs":return self.send(202,{"id":queue.submit(Config(**data))})
                if self.path.startswith("/api/jobs/") and self.path.endswith("/cancel"):
                    key=self.path.split("/")[-2];ok=queue.cancel(key);return self.send(200 if ok else 409,{"cancelled":ok})
                return self.send(404,{"error":"not found"})
            except (ValueError,TypeError,OverflowError) as e:return self.send(400,{"error":str(e)})
    return Handler
def main():
    p=argparse.ArgumentParser();p.add_argument("--host",default="127.0.0.1");p.add_argument("--port",type=int,default=8000);p.add_argument("--state",default=".runtime");a=p.parse_args()
    q=Queue(a.state);server=ThreadingHTTPServer((a.host,a.port),handler(q))
    print(f"NeuralCore lab running on http://{a.host}:{a.port}",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();q.close()
if __name__=="__main__":main()
