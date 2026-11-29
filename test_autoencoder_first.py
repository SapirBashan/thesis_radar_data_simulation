import unittest
import numpy as np
import torch
from autoencoder_first_test import IQAutoencoder, normalize, encode, decode, metrics, HEADER

class TestAE(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.model=IQAutoencoder(64).eval()
        self.device=torch.device('cpu')
        self.key=b'x'*32
        r=np.random.default_rng(42)
        self.x=(r.normal(size=(1,256,32))+1j*r.normal(size=(1,256,32))).astype('<c8')

    def test_roundtrip(self):
        stream=encode(self.model,self.x,self.key,self.device)
        self.assertEqual(len(stream),8192+48)
        y=decode(self.model,stream,self.key,self.device)
        a,s=normalize(self.x)
        with torch.no_grad():
            b=self.model(torch.from_numpy(a)[None])[0].numpy()
        np.testing.assert_allclose(y,((b[0]+1j*b[1])*s)[None],rtol=1e-6,atol=1e-7)
        self.assertTrue(np.isfinite(metrics(self.x,y)['sqnr_db']))

    def test_invalid_stream(self):
        b=encode(self.model,self.x,self.key,self.device)
        for bad in (b[:-1],b[:-1]+bytes([b[-1]^1])):
            with self.assertRaises(ValueError): decode(self.model,bad,self.key,self.device)
        with self.assertRaises(ValueError): decode(self.model,b,b'y'*32,self.device)

    def test_gradients(self):
        self.model.train()
        a,_=normalize(self.x)
        x=torch.from_numpy(a)[None]
        (self.model(x)-x).square().mean().backward()
        self.assertGreater(self.model.encoder[0].weight.grad.abs().sum().item(),0)

if __name__=='__main__': unittest.main()
