"""AE-01: quantized I/Q convolutional autoencoder. Run from thesis repo root."""
import argparse
import csv
import hashlib
import json
import random
import struct
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SHAPE = (1, 256, 32)
HEADER = struct.Struct('<8s32sfI')  # version, checkpoint hash, RMS, payload CRC
MAGIC = b'IQAE0001'


class IQAutoencoder(nn.Module):
    def __init__(self, channels=64, step=1/16):
        super().__init__()
        self.channels, self.step = channels, step
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, channels, 4, 2, 1))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(channels, 64, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 2, 4, 2, 1))

    def codes(self, z):
        return (z.float()/self.step).round().clamp(-127, 127)

    def forward(self, x):
        z = self.encoder(x)
        q = self.codes(z)*self.step
        # Straight-through estimator: actual rounding in forward pass.
        z = z + (q-z).detach() if self.training else q
        return self.decoder(z)


def normalize(x):
    if x.shape != SHAPE or x.dtype != np.dtype('complex64') or not np.isfinite(x).all():
        raise ValueError(f'Expected finite complex64 {SHAPE}, got {x.shape} {x.dtype}')
    scale = np.float32(np.sqrt(np.mean(np.abs(x.astype(np.complex128))**2)))
    if scale == 0:
        scale = np.float32(1)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid scale')
    return np.stack([x[0].real/scale, x[0].imag/scale]).astype(np.float32), scale


def dataset(args, split, n):
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, split]))
    if not args.fixture:
        from radar_baselines.radar import SceneGenerator, Settings
        generator = SceneGenerator(Settings(seed=args.seed))
    raw = np.empty((n, *SHAPE), dtype='<c8')
    data = np.empty((n, 2, 256, 32), dtype=np.float32)
    manifest = []
    for i in range(n):
        if args.fixture:
            # Independent complex noise: software smoke test, not radar evidence.
            x = ((rng.standard_normal(SHAPE)+1j*rng.standard_normal(SHAPE))/np.sqrt(2)).astype('<c8')
            meta = dict(split=split, index=i, fixture=True)
        else:
            snr = float(rng.choice([-20., -10., 0.]))
            rcs = float(rng.choice([0.25, 1., 4.]))
            x, meta = generator.scene(snr, rcs, split, i, target=bool(i%4))
        data[i], scale = normalize(x)
        raw[i] = x
        manifest.append(dict(meta, normalization_scale=float(scale)))
    return raw, torch.from_numpy(data), manifest


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def encode(model, x, fingerprint, device):
    y, scale = normalize(x)
    z = model.encoder(torch.from_numpy(y)[None].to(device))
    payload = model.codes(z).to(torch.int8).cpu().numpy().tobytes()
    return HEADER.pack(MAGIC, fingerprint, scale, zlib.crc32(payload))+payload


@torch.inference_mode()
def decode(model, stream, fingerprint, device):
    if len(stream) < HEADER.size:
        raise ValueError('Truncated stream')
    magic, model_hash, scale, crc = HEADER.unpack_from(stream)
    payload = stream[HEADER.size:]
    if (magic != MAGIC or model_hash != fingerprint or len(payload) != model.channels*128
            or zlib.crc32(payload) != crc or not np.isfinite(scale) or scale <= 0):
        raise ValueError('Invalid stream or incorrect checkpoint')
    codes = np.frombuffer(payload, dtype=np.int8).copy().reshape(1, model.channels, 32, 4)
    if np.any(codes == -128):
        raise ValueError('Reserved code')
    z = torch.from_numpy(codes).to(device=device, dtype=torch.float32)*model.step
    y = model.decoder(z)[0].cpu().numpy()
    return ((y[0]+1j*y[1])*scale).astype('<c8')[None]


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = IQAutoencoder(ckpt['channels'], ckpt['step']).to(device)
    model.load_state_dict(ckpt['model']); model.eval()
    return model, hashlib.sha256(Path(path).read_bytes()).digest()


def metrics(x, y):
    x, y = x.astype(np.complex128), y.astype(np.complex128)
    if x.shape != y.shape or not np.isfinite(y).all():
        raise ValueError('Invalid reconstruction')
    power, mse = np.mean(abs(x)**2), np.mean(abs(x-y)**2)
    floor = .1*np.sqrt(power)
    eligible = abs(x)>floor
    valid = eligible & (abs(y)>floor)
    phase = np.angle(y[valid]*np.conj(x[valid]))
    denom = np.linalg.norm(x.ravel())*np.linalg.norm(y.ravel())
    return dict(mse=float(mse), nmse=float(mse/max(power,1e-300)),
                sqnr_db=float(10*np.log10(max(power,1e-300)/max(mse,1e-300))),
                phase_rmse_rad=float(np.sqrt(np.mean(phase**2))) if valid.any() else None,
                phase_coverage=float(valid.sum()/max(eligible.sum(),1)),
                coherence=float(min(1.,abs(np.vdot(x,y))/denom)) if denom else 0.)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, n = 0., 0
    with torch.set_grad_enabled(training):
        for (x,) in loader:
            x = x.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = (model(x)-x).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            if training:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step()
            total += loss.item()*len(x); n += len(x)
    return total/n


def plots(out, history, rows, x, y):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7,4))
    for key in ('train_mse','val_mse'):
        ax.plot([r['epoch'] for r in history],[r[key] for r in history],label=key)
    ax.set(xlabel='Epoch',ylabel='Normalized component MSE',yscale='log'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'training.png',dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2,3,figsize=(12,6),constrained_layout=True)
    for i,part in enumerate((np.real,np.imag)):
        a,b=part(x[0]),part(y[0]); lim=max(float(np.max(abs(a))),1e-30)
        for ax,d,title in zip(axes[i],(a,b,b-a),('Original','Reconstructed','Error')):
            im=ax.imshow(d,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax.set(title=('I: ' if i==0 else 'Q: ')+title,xlabel='Pulse',ylabel='Sample')
        fig.colorbar(im,ax=axes[i].tolist(),shrink=.8)
    fig.savefig(out/'iq_reconstruction.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for name in sorted({r['method'] for r in rows}):
        sub=[r for r in rows if r['method']==name]
        ax.scatter(np.mean([r['bits_per_complex'] for r in sub]),np.mean([r['sqnr_db'] for r in sub]),label=name)
    ax.set(xlabel='Actual bits per complex sample',ylabel='Mean frame SQNR (dB)'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/'rate_distortion.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    for k,v in [('train',4096),('val',512),('test',256),('epochs',30),('batch-size',64),('seed',20261027)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--latent-channels',type=int,default=64,choices=[16,32,64,96,128])
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--device',choices=['cuda','cpu','auto'],default='cuda')
    p.add_argument('--fixture',action='store_true',help='Software-only independent noise smoke test; no BAQ.')
    args=p.parse_args()
    if min(args.train,args.val,args.test,args.epochs,args.batch_size)<=0 or args.lr<=0:
        p.error('Counts and learning rate must be positive')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check nvidia-smi and the installed PyTorch build.')
    if device.type=='cpu':
        torch.set_num_threads(min(torch.get_num_threads(),4))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    out=args.output; out.mkdir(parents=True,exist_ok=False)
    print('Device:',torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',flush=True)
    print('Generating data...',flush=True)
    _,train,tm=dataset(args,11,args.train); del _
    _,val,vm=dataset(args,12,args.val); del _
    write_json(out/'train_manifest.json',tm); write_json(out/'val_manifest.json',vm)
    loaders=[DataLoader(TensorDataset(t),batch_size=args.batch_size,shuffle=s,
                        generator=torch.Generator().manual_seed(args.seed),pin_memory=device.type=='cuda')
             for t,s in [(train,True),(val,False)]]
    model=IQAutoencoder(args.latent_channels).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-5)
    def git(*a):
        try: return subprocess.check_output(['git',*a],stderr=subprocess.DEVNULL,text=True).strip()
        except (OSError,subprocess.CalledProcessError): return 'unavailable'
    write_json(out/'config.json',dict(args=vars(args)|{'output':str(out)},torch=str(torch.__version__),numpy=np.__version__,
        cuda=torch.version.cuda,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
        git_commit=git('rev-parse','HEAD'),git_status=git('status','--porcelain'),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        parameters=sum(v.numel() for v in model.parameters()),quant_step=model.step,
        input_shape=list(SHAPE),seed_namespaces={'train':11,'val':12,'test':13}))
    best,history=float('inf'),[]; path=out/'best_model.pt'
    for i in range(1,args.epochs+1):
        start=time.perf_counter(); tr=epoch(model,loaders[0],device,opt); va=epoch(model,loaders[1],device)
        history.append(dict(epoch=i,train_mse=tr,val_mse=va,seconds=time.perf_counter()-start))
        write_csv(out/'history.csv',history)
        if va<best:
            best=va; torch.save(dict(model=model.state_dict(),channels=model.channels,step=model.step,epoch=i),path)
        print(f'Epoch {i:03}/{args.epochs} | train={tr:.6f} val={va:.6f}',flush=True)
    model,fingerprint=load_model(path,device)
    print('Evaluating held-out frames...',flush=True)
    raw,_,meta=dataset(args,13,args.test); del _
    write_json(out/'test_manifest.json',meta)
    codecs=[]
    if not args.fixture:
        from radar_baselines.codecs import Codec,SampleBlock
        codecs=[Codec('baq',bits=b,block_complex_samples=64) for b in (2,4,6,8)]
    # Warm up both encoder and decoder; not included in exploratory timing.
    decode(model,encode(model,raw[0],fingerprint,device),fingerprint,device); sync(device)
    for c in codecs: c.decode(c.encode(SampleBlock(raw[0])))
    rows=[]
    for i,(x,m) in enumerate(zip(raw,meta)):
        sync(device); t0=time.perf_counter(); blob=encode(model,x,fingerprint,device); sync(device); t1=time.perf_counter()
        y=decode(model,blob,fingerprint,device); sync(device); t2=time.perf_counter()
        results=[('ae_int8',blob,y,1000*(t1-t0),1000*(t2-t1))]
        for c in codecs:
            t0=time.perf_counter(); b=c.encode(SampleBlock(x)); t1=time.perf_counter(); r=c.decode(b).iq(); t2=time.perf_counter()
            results.append((c.name,b,r,1000*(t1-t0),1000*(t2-t1)))
        for name,b,r,enc_ms,dec_ms in results:
            rows.append(dict(frame=i,method=name,nominal_snr_db=m.get('nominal_snr_db'),source_bytes=x.nbytes,
                encoded_bytes=len(b),compression_ratio=x.nbytes/len(b),bits_per_complex=8*len(b)/x.size,
                encode_ms=enc_ms,decode_ms=dec_ms,**metrics(x,r)))
        if i==0:
            (out/'example.iqae').write_bytes(blob)
            np.save(out/'original.npy',x,allow_pickle=False); np.save(out/'reconstructed.npy',y,allow_pickle=False)
            np.testing.assert_allclose(y,decode(model,(out/'example.iqae').read_bytes(),fingerprint,device),rtol=1e-5,atol=1e-30)
            example=(x,y)
    write_csv(out/'test_metrics.csv',rows)
    summary=[]
    for name in sorted({r['method'] for r in rows}):
        sub=[r for r in rows if r['method']==name]; item=dict(method=name,frames=len(sub))
        for k in ('encoded_bytes','compression_ratio','bits_per_complex','nmse','sqnr_db','phase_rmse_rad','phase_coverage','coherence','encode_ms','decode_ms'):
            values=[r[k] for r in sub if r[k] is not None]; item['mean_'+k]=float(np.mean(values)) if values else None
        summary.append(item)
        print(f"{name:18s} {item['mean_bits_per_complex']:.3f} bits/complex | SQNR {item['mean_sqnr_db']:.3f} dB",flush=True)
    write_json(out/'summary.json',dict(best_val_mse=best,checkpoint_bytes=path.stat().st_size,
        model_sha256=fingerprint.hex(),fixture=args.fixture,methods=summary))
    plots(out,history,rows,*example); print('Results:',out.resolve(),flush=True)


if __name__=='__main__':
    main()
