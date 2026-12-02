import unittest,tempfile,time,threading,json,urllib.request
from pathlib import Path
import numpy as np
from neuralcore.model import MLP,Optimizer,softmax,gradient_check
from neuralcore.train import Config,train,data
from neuralcore.jobs import Queue
from neuralcore.server import handler
from http.server import ThreadingHTTPServer
class Tests(unittest.TestCase):
    def test_softmax(self):
        s=softmax(np.array([[1000.,1001.,1002.]]));self.assertAlmostEqual(s.sum(),1);self.assertTrue(np.isfinite(s).all())
    def test_gradients(self):self.assertTrue(gradient_check()["passed"])
    def test_deep(self):
        self.assertTrue(gradient_check(depth=3)["passed"]);self.assertGreater(train(Config(depth=3,epochs=10))["test_accuracy"],.85)
    def test_shape(self):self.assertEqual(MLP(4,5,3).predict(np.zeros((2,4))).shape,(2,))
    def test_optimizers(self):
        for k in ("sgd","momentum","adam"):
            p={"x":np.array([1.])};Optimizer(k,.01,p).step(p,{"x":np.array([2.])});self.assertLess(p["x"][0],1)
    def test_bad_config(self):
        for kw in ({"epochs":0},{"hidden":True},{"lr":float("nan")},{"optimizer":"bad"},{"seed":-1}):
            with self.assertRaises(ValueError):Config(**kw).validate()
    def test_split(self):
        x,v,t,y,yv,yt=data();self.assertEqual(len(x)+len(v)+len(t),1797);self.assertEqual(len(t),360)
    def test_learning(self):
        with tempfile.TemporaryDirectory() as d:
            r=train(Config(epochs=10),output=d);self.assertGreater(r["test_accuracy"],.85)
            self.assertEqual(len(r["history"]),10);self.assertEqual(np.array(r["confusion_matrix"]).sum(),360)
            self.assertTrue((Path(d)/"weights.npz").exists())
    def test_reproducibility(self):
        a=train(Config(epochs=2));b=train(Config(epochs=2));self.assertEqual(a["history"],b["history"])
    def test_cancel(self):
        with self.assertRaises(InterruptedError):train(Config(epochs=2),cancel=lambda:True)
    def test_queue_and_api(self):
        with tempfile.TemporaryDirectory() as d:
            q=Queue(d);server=ThreadingHTTPServer(("127.0.0.1",0),handler(q));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            url=f"http://127.0.0.1:{server.server_port}"
            try:
                self.assertIn(b"Experiment workspace",urllib.request.urlopen(url).read())
                req=urllib.request.Request(url+"/api/jobs",data=b'{"epochs":2}',headers={"Content-Type":"application/json"})
                key=json.load(urllib.request.urlopen(req))["id"]
                end=time.time()+10
                while time.time()<end:
                    j=json.load(urllib.request.urlopen(url+"/api/jobs/"+key))
                    if j["status"] in ("completed","failed"):break
                    time.sleep(.1)
                self.assertEqual(j["status"],"completed");self.assertEqual(len(j["progress"]),2)
                self.assertTrue((Path(d)/key/"weights.npz").exists())
                bad=urllib.request.Request(url+"/api/jobs",data=b'{"epochs":9999}',headers={"Content-Type":"application/json"})
                with self.assertRaises(urllib.error.HTTPError) as e:urllib.request.urlopen(bad)
                self.assertEqual(e.exception.code,400)
            finally:server.shutdown();server.server_close();q.close()
if __name__=="__main__":unittest.main()
