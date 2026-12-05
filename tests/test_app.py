import unittest,tempfile,threading,json,urllib.request,urllib.error
from pathlib import Path
import app,joblib
class TestApp(unittest.TestCase):
    def test_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            original=app.DB; app.DB=Path(tmp)/'test.db'
            server=app.ThreadingHTTPServer(('127.0.0.1',0),app.Handler); server.model=joblib.load(app.ROOT/'models/model.joblib'); t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
            base=f'http://127.0.0.1:{server.server_port}'
            def req(path,data=None):
                return urllib.request.urlopen(urllib.request.Request(base+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})).read()
            try:
                self.assertIn(b'Placement Compass',req('/')); self.assertIn(b'function analytics',req('/static/app.js'))
                self.assertEqual(len(json.loads(req('/api/metrics'))['models']),6)
                sample=dict(zip(app.FIELDS,[82,85,8.2,2,4,78,80,75,82,3,0])); r=json.loads(req('/api/predict',sample));self.assertTrue(0<=r['probability']<=1)
                h=json.loads(req('/api/history'));self.assertEqual(len(h),1); self.assertIn(b'probability',req('/api/export'));req('/api/delete',{'id':h[0]['id']});self.assertEqual(json.loads(req('/api/history')),[])
                with self.assertRaises(urllib.error.HTTPError) as e:req('/api/predict',dict(sample,cgpa=11))
                self.assertEqual(e.exception.code,400)
            finally:server.shutdown();server.server_close();t.join();app.DB=original
