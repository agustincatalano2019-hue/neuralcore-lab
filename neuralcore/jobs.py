"""Single-worker durable job queue, with bounded submission and cancellation."""
import json,sqlite3,threading,time,uuid
from pathlib import Path
from dataclasses import asdict
from .train import Config,train
class Queue:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.db=self.root/"jobs.sqlite"
        self.lock=threading.Lock();self.stop_event=threading.Event()
        with self.connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, created REAL, status TEXT, config TEXT, progress TEXT, result TEXT, error TEXT)")
            c.execute("UPDATE jobs SET status='failed',error='worker restarted' WHERE status='running'")
        self.worker=threading.Thread(target=self.loop,daemon=True);self.worker.start()
    def connect(self):
        c=sqlite3.connect(self.db,timeout=10);c.row_factory=sqlite3.Row;return c
    def submit(self,config):
        config.validate()
        with self.lock,self.connect() as c:
            if c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]>=5:raise ValueError("queue capacity reached")
            key=uuid.uuid4().hex
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?)",(key,time.time(),"queued",json.dumps(asdict(config)),"[]",None,None))
        return key
    def decode(self,r):
        d=dict(r)
        for k in ("config","progress","result"):
            if d[k] is not None:d[k]=json.loads(d[k])
        return d
    def list(self):
        with self.connect() as c:return [self.decode(r) for r in c.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT 30")]
    def get(self,key):
        with self.connect() as c:r=c.execute("SELECT * FROM jobs WHERE id=?",(key,)).fetchone()
        return self.decode(r) if r else None
    def cancel(self,key):
        with self.lock,self.connect() as c:
            return c.execute("UPDATE jobs SET status='cancelled' WHERE id=? AND status IN ('queued','running')",(key,)).rowcount==1
    def loop(self):
        while not self.stop_event.is_set():
            with self.lock,self.connect() as c:
                row=c.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
                if row:c.execute("UPDATE jobs SET status='running' WHERE id=?",(row["id"],))
            if not row:self.stop_event.wait(.15);continue
            key=row["id"];history=[]
            def progress(metric):
                history.append(metric)
                with self.connect() as c:c.execute("UPDATE jobs SET progress=? WHERE id=? AND status='running'",(json.dumps(history),key))
            try:
                result=train(Config(**json.loads(row["config"])),progress,lambda:self.stop_event.is_set() or self.get(key)["status"]=="cancelled",self.root/key)
                with self.lock,self.connect() as c:c.execute("UPDATE jobs SET status='completed',result=? WHERE id=? AND status='running'",(json.dumps(result),key))
            except Exception as e:
                with self.lock,self.connect() as c:c.execute("UPDATE jobs SET status='failed',error=? WHERE id=? AND status='running'",(str(e)[:200],key))
    def close(self):
        self.stop_event.set();self.worker.join(timeout=10)
