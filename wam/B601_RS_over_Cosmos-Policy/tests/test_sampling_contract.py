import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
import json
import types
import unittest
from unittest.mock import patch
import numpy as np
import client
from wire import SCHEMA,encode_request,decode_request


class SamplingContractTests(unittest.TestCase):
    def setUp(self):
        self.obs=dict(primary_image=np.zeros((224,224,3),np.uint8),wrist_image=np.zeros((224,224,3),np.uint8),proprio=np.zeros(7))
    def tearDown(self):client.close_transport();client.configure_transport(steps=5)
    def test_legacy_decoder_stays_five_steps(self):
        body=encode_request(self.obs,'test',1.,steps=2)
        with self.assertRaises(ValueError):decode_request(body)
        decoded=decode_request(body,allowed_steps=(1,2,3,5))
        np.testing.assert_array_equal(decoded['proprio'],self.obs['proprio'])
    def test_unknown_and_boolean_steps_rejected(self):
        for steps in (True,4,0,-1):
            with self.subTest(steps=steps),self.assertRaises(ValueError):
                decode_request(encode_request(self.obs,'test',1.,steps=steps),allowed_steps=(1,2,3,5))
    def fake_session(self,reply_steps,request_steps=2):
        def post(url,data,headers,timeout):
            body=json.loads(data)
            self.assertEqual(body['steps'],request_steps)
            reply=dict(schema=SCHEMA,request_id=body['request_id'],model_sha256=client.MODEL_SHA,
                       actions=np.zeros((16,7)).tolist(),denoising_steps=reply_steps)
            return types.SimpleNamespace(raise_for_status=lambda:None,json=lambda:reply)
        return types.SimpleNamespace(post=post)
    def test_wrong_response_sampling_configuration_is_rejected(self):
        client.configure_transport(steps=2)
        with patch('client.transport_session',return_value=self.fake_session(5)):
            with self.assertRaisesRegex(ValueError,'step count'):client.query('http://unused',self.obs,1.)
    def test_two_step_identity_is_verified(self):
        client.configure_transport(steps=2)
        with patch('client.transport_session',return_value=self.fake_session(2)):
            actions,response=client.query('http://unused',self.obs,1.)
        self.assertEqual(actions.shape,(16,7));self.assertEqual(response['denoising_steps'],2)


    def test_one_step_identity_is_verified(self):
        client.configure_transport(steps=1)
        decode_request(encode_request(self.obs,'test',1.,steps=1),allowed_steps=(1,2,3,5))
        with patch('client.transport_session',return_value=self.fake_session(1,request_steps=1)):
            actions,response=client.query('http://unused',self.obs,1.)
        self.assertEqual(actions.shape,(16,7));self.assertEqual(response['denoising_steps'],1)


if __name__=='__main__':unittest.main()
