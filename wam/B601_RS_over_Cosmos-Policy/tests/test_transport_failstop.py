"""Hardware-free deadlines, cancellation, readiness and stale-response checks."""
import gzip,json,sys,threading,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import requests
import client
from wire import SCHEMA
from episode_guard import accept_chunk
from runtime_config import load_profile,episode_argv

class TransportFailureTests(unittest.TestCase):
    def setUp(self):
        self.obs=dict(proprio=np.zeros(7),primary_image=np.zeros((224,224,3),np.uint8),wrist_image=np.zeros((224,224,3),np.uint8))
        self.cancel=threading.Event();self.closed=threading.Event()
        client.configure_transport(compress=True,cancel_event=self.cancel)
    def tearDown(self):client.close_transport();client.configure_transport()
    def reply(self,data,status=200):
        body=json.loads(gzip.decompress(data))
        payload=dict(schema=SCHEMA,request_id=body['request_id'],model_sha256=client.MODEL_SHA,denoising_steps=5,actions=np.zeros((16,7)).tolist())
        def check():
            if status>=400:raise requests.HTTPError(str(status))
        return SimpleNamespace(raise_for_status=check,json=lambda:payload,close=self.closed.set)
    def test_errors_and_busy_are_never_retried(self):
        for failure in [requests.ReadTimeout('lost reply'),requests.ConnectionError('reset'),requests.exceptions.ChunkedEncodingError('truncated'),409,429,500,503]:
            calls=[]
            def post(url,data,**kw):
                calls.append(data);self.assertEqual(kw['timeout'],(3.,15.))
                if isinstance(failure,Exception):raise failure
                return self.reply(data,failure)
            with self.subTest(failure=failure),patch('client.transport_session',return_value=SimpleNamespace(post=post)):
                with self.assertRaises(requests.RequestException):client.query('http://unused',self.obs,1.)
            self.assertEqual(len(calls),1)
    def test_deadline_discards_late_success_and_releases_response(self):
        release=threading.Event();calls=[]
        def post(url,data,**kw):calls.append(data);release.wait(1);return self.reply(data)
        began=time.monotonic()
        with patch('client.transport_session',return_value=SimpleNamespace(post=post)),patch('request_lifecycle.REQUEST_TIMEOUT_SECONDS',.05):
            try:
                with self.assertRaisesRegex(TimeoutError,'pending action discarded'):client.query('http://unused',self.obs,1.)
                self.assertLess(time.monotonic()-began,.5);self.assertEqual(len(calls),1)
            finally:release.set()
        self.assertTrue(self.closed.wait(1))
    def test_stop_cancels_pending_socket_without_waiting_for_response(self):
        entered=threading.Event();release=threading.Event()
        def post(url,data,**kw):entered.set();release.wait(1);return self.reply(data)
        def stop():entered.wait(1);self.cancel.set()
        threading.Thread(target=stop,daemon=True).start()
        with patch('client.transport_session',return_value=SimpleNamespace(post=post)):
            try:
                with self.assertRaises(client.QueryCancelled):client.query('http://unused',self.obs,1.)
            finally:release.set()
        self.assertTrue(self.closed.wait(1))
    def test_identity_checks_and_unique_logical_requests(self):
        ids=[]
        def post(url,data,**kw):ids.append(json.loads(gzip.decompress(data))['request_id']);return self.reply(data)
        with patch('client.transport_session',return_value=SimpleNamespace(post=post)):
            for _ in range(2):
                actions,response=client.query('http://unused',self.obs,1.)
                self.assertEqual(actions.shape,(16,7));self.assertEqual(response['communication_attempts'],1)
                self.assertEqual(response['communication_retries'],0)
        self.assertNotEqual(*ids)
        def wrong(url,data,**kw):
            r=self.reply(data);body=r.json();body['model_sha256']='0'*64;r.json=lambda:body;return r
        with patch('client.transport_session',return_value=SimpleNamespace(post=wrong)):
            with self.assertRaisesRegex(ValueError,'identity/model'):client.query('http://unused',self.obs,1.)
    def test_default_profile_enables_filters(self):
        c=load_profile();self.assertIs(c['disable_action_filters'],False)
        self.assertNotIn('--disable-action-filters',episode_argv(c,'unused'))
    def test_chunk_age_and_generation_boundaries(self):
        r=dict(generation=1,captured_monotonic=10.,state=np.zeros(7),actions=np.zeros((16,7)))
        accept_chunk(r,12.,np.zeros(7),1,max_age=2.0)
        for now,generation,bad_actions in [(12.001,1,False),(9.499,1,False),(11.,2,False),(11.,1,True)]:
            chunk=dict(r,actions=np.full((16,7),float('nan')) if bad_actions else r['actions'])
            with self.subTest(now=now,generation=generation,bad_actions=bad_actions):
                with self.assertRaises(ValueError):accept_chunk(chunk,now,np.zeros(7),generation,max_age=2.0)

if __name__=='__main__':unittest.main()
