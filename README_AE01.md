# AE-01 — First quantized I/Q convolutional autoencoder

Copy `autoencoder_first_test.py`, `AE01.ipynb`, and (optionally) this README and the unit test into the root of `thesis_radar_data_simulation`, next to `radar_baselines/`. No simulator changes are required. The notebook is optional; use either it or the terminal commands below.

## Environment

Use the existing CUDA-enabled PyTorch environment in your GPU notebook. Check:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA missing')"
python -m pip install -r requirements-baselines.txt
```

If PyTorch is missing, install the CUDA-compatible build using https://pytorch.org/get-started/locally/ for the installed NVIDIA driver. Do not blindly replace a working CUDA build.

## First run (GPU smoke test)

```bash
python -u autoencoder_first_test.py --device cuda --train 128 --val 32 --test 32 --epochs 3 --batch-size 16 --output results/ae_smoke_01
```

Then train the preliminary baseline (not a final statistical study):

```bash
python -u autoencoder_first_test.py --device cuda --train 4096 --val 512 --test 256 --epochs 30 --batch-size 64 --latent-channels 64 --output results/ae01_c64
```

Use a NEW output directory each time; the script refuses to overwrite results. If CUDA runs out of memory, use `--batch-size 16` or `32`. The program pre-generates scenes on the CPU, so GPU utilization is expected to be low during that step. The default full dataset uses roughly 0.3 GiB of normalized training data plus temporary raw data and framework overhead. No AMP is used initially for simplicity. Stop the GPU instance after saving your results.

## Method and outputs

- Reuses `radar_baselines.radar.SceneGenerator` (default settings, single receiver, 256 samples × 32 pulses) and uses disjoint seed namespaces 11, 12, 13. A new random selection from the default SNR/RCS grid is made per frame; every fourth frame is noise-only. This is a preliminary random mixture, not the same exact classical experiment grid.
- Preserves I and Q as separate channels; per-frame complex RMS is serialized as float32. Optimizes normalized component MSE using AdamW and a straight-through quantizer. Quantization step is 1/16, with signed INT8 codes restricted to [-127,127]. No entropy coding, complex-valued convolutions, task-aware training or ADC16 study yet.
- Three strided convolutions, three transposed convolutions. Decoder needs the shared checkpoint. Its full file size is reported separately. Frame bytes = 48-byte header + 128 × latent channels. Header contains magic/version, checkpoint SHA-256, float32 scale and payload CRC32. Fixed shape is part of v1 codec definition.
- Selects checkpoint by held-out validation loss and evaluates a separate test set. BAQ 2/4/6/8 bits per I or Q component uses existing repository codec on the same test frames, and full streams are counted. The bitrates may not match exactly. Rate is bits per complex sample (I+Q), not bits per component.
- Outputs `config.json`, split manifests, `history.csv`, `best_model.pt`, `test_metrics.csv`, `summary.json`, `example.iqae`, `original.npy`, `reconstructed.npy`, `training.png`, `iq_reconstruction.png`, `rate_distortion.png`. Timing is exploratory: GPU AE vs CPU BAQ, warmed up, host transfer included, not a hardware-neutral benchmark.
- Phase RMSE uses samples whose original and reconstructed amplitudes exceed 0.1 × original frame RMS; phase coverage counts valid samples relative to original eligible samples. SQNR is mean of framewise dB values in summary. These are reconstruction metrics, not target-detection metrics. Do not claim H2 or measured-data performance from this run.
- The comparison can be extended by independent training with 32, 64 and 96 latent channels, preserving seed and dataset counts. Do not use test results for tuning; use validation or a new final test set. Record multiple training seeds for a later formal study.

## Decode the stored example independently

```python
from pathlib import Path
import torch
from autoencoder_first_test import load_model, decode
p = Path('results/ae01_c64')
d = torch.device('cpu')
model, fingerprint = load_model(p/'best_model.pt', d)
xhat = decode(model, (p/'example.iqae').read_bytes(), fingerprint, d)
print(xhat.shape, xhat.dtype)
```

## Verification and limitations

The script was compiled and a two-epoch CPU fixture run completed locally, including checkpoint reload, serialized stream decode and plot generation. The full GitHub simulator dependency stack and CUDA hardware were not available in that execution environment. Run the GPU smoke test before the larger experiment. `--fixture` is independent complex noise only and skips BAQ; never report its output as radar results.

## Reading list

- Hinton & Salakhutdinov (2006): https://pubmed.ncbi.nlm.nih.gov/16873662/
- Ballé et al. (2017): https://arxiv.org/abs/1611.01704
- Ballé et al. (2018): https://arxiv.org/abs/1802.01436
- Trabelsi et al. (2018): https://www.microsoft.com/en-us/research/publication/deep-complex-networks/
- Fuchs et al. (2021): https://arxiv.org/abs/2105.00929
- Asiyabi et al. (2025): https://elib.dlr.de/211936/ (SAR; DOI 10.1109/JSTSP.2025.3558651)
- Park et al. (2026): https://arxiv.org/abs/2603.17979

The implementation is a new simple baseline inspired by these concepts, not a replication of any paper.
