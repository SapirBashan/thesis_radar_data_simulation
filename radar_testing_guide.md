# Radar Thesis Repository — Testing & Experiment Guide

> **Repository:** [SapirBashan/thesis_radar_data_simulation](https://github.com/SapirBashan/thesis_radar_data_simulation)  
> **Last updated:** November 17, 2026  
> **Platform:** Windows PowerShell · Python virtual environment (`.venv`)

This is a practical reference for **running the radar simulator, verifying the code after changes, and interpreting compression and detection results**. A passing test only verifies its specific assertions: it is **not** proof that the synthetic radar model is physically realistic or that the results are publication-ready.

## Quick start: the commands you'll use most

Run all discovered automated tests from the **repository root**:

```powershell
python -m pytest -q
```

Run the 35 classical baseline regression cases with individual names:

```powershell
python -m pytest tests/test_classical_baselines.py -v
```

Run either interactive simulation:

```powershell
python radar_simulator_v2/run_demo.py raw
python radar_simulator_v2/run_demo.py scan --seed 42
```

Run an end-to-end compression smoke experiment (choose a **new** output directory every time):

```powershell
python -m radar_baselines.experiment --config experiments/classical_smoke.json --output results/smoke_test_03 --save-dataset
```

---

## 1. Environment setup and troubleshooting

Run commands from the repository root. For your current Windows checkout:

```powershell
cd C:\Users\Saan0721\PycharmProjects\thesis_radar_data_simulation
```

Check which Python is being used:

```powershell
python -c "import sys; print(sys.executable); print(sys.version)"
```

It should point into the project's `.venv`. Confirm that `pip` is available:

```powershell
python -m pip --version
```

If you get **`No module named pip`**, restore it in the active environment:

```powershell
python -m ensurepip --upgrade
```

Install the classical baseline requirements:

```powershell
python -m pip install -r requirements-baselines.txt
```

If the radar demos are missing dependencies, install their requirements too:

```powershell
python -m pip install -r radar_simulator_v2/requirements.txt
```

Confirm that the `zstandard` codec library imports correctly:

```powershell
python -c "import zstandard; print('zstandard OK:', zstandard.__version__)"
```

Check that pytest is installed:

```powershell
python -m pytest --version
```

**Interpretation:** These checks verify your **Python environment**, not the radar simulation or compression mathematics.

## 2. Interactive simulator demonstrations

### Raw receiver signal display

```powershell
python radar_simulator_v2/run_demo.py raw
```

Opens power plots for the radar's **16 receiver antenna elements** (a 4×4 array in this demo). The horizontal axis is fast-time/range sample index; the vertical axis is pulse/slow-time index. Bright vertical features indicate echoes appearing near the same range over many pulses. The plot shows power/magnitude, **not complex phase**.

**Pass condition:** The program opens the expected plots without crashing. This is a **visual smoke check**, not an automated range, Doppler, SNR, or physics accuracy test.

### Animated radar scan

```powershell
python radar_simulator_v2/run_demo.py scan --seed 42
```

Exercises interactive beam scanning and radar processing with a chosen NumPy random seed. Close the plot window to stop it. Again, this is a demo, **not** an automated regression test.

### Why `test_generator.py` collected zero tests

The existing `radar_simulator_v2/radar_signal_simulator/tests/test_generator.py` is mainly a plotting example and doesn't define pytest test functions. For direct pytest import from the root, the original simulator source may need to be added to `PYTHONPATH` **for that terminal session**:

```powershell
$env:PYTHONPATH = "$PWD\radar_simulator_v2\radar_signal_simulator"
python -m pytest radar_simulator_v2/radar_signal_simulator/tests/test_generator.py -v
```

**`collected 0 items` is not a pass:** no assertions ran. Prefer the real automated tests below.

---

## 3. Targeted radar and detection tests

All commands in this section run from the repository root. `-v` prints each test case; `-k` selects tests whose names match the expression.

### 3.1 Target range and Doppler

```powershell
python -m pytest tests/test_classical_baselines.py -k "known_target_detected_at_expected_range_and_doppler" -v
```

**Checks:** A synthetic target with known location and radial velocity is detected within the test's expected range and Doppler matching tolerances. This found the adjacent-range detection merge bug in `psp/pipeline.py`.

**Expected:** `1 passed`. This covers one synthetic reference scene, not all radar configurations.

### 3.2 SNR must not change with CFAR threshold

```powershell
python -m pytest tests/test_classical_baselines.py -k "reported_power_ratio_uses_unscaled_noise_and_is_threshold_invariant" -v
```

**Checks:** With an identical signal, changing the detector threshold to 2, 3, and 4 must not change the reported signal-to-noise power ratio. The expected SNR for each is approximately **15.44 dB**. This caught use of the **threshold-multiplied** noise estimate as if it were raw noise power.

**Expected:** `1 passed`.

### 3.3 SNR must not change with absolute power scale

```powershell
python -m pytest tests/test_classical_baselines.py -k "reported_power_ratio_is_invariant_to_small_physical_power_scale" -v
```

**Checks:** Very small signal/noise powers, including a scaling of `1e-18`, preserve the same signal-to-noise **ratio**. It guards against adding a large fixed epsilon to tiny radar powers.

**Expected:** `1 passed` (approximately **15.44 dB** in both scenarios).

### 3.4 Reject invalid CFAR thresholds

```powershell
python -m pytest tests/test_classical_baselines.py -k "detector_rejects_invalid_threshold_for_noise_unscaling" -v
```

**Checks:** CFAR threshold values `0`, `-1`, `NaN`, and `inf` each raise `ValueError`, rather than producing misleading detections or invalid SNR values.

**Expected:** `4 passed` (one parametrized case per invalid value).

### 3.5 Correct adjacent-hit merging

```powershell
python -m pytest tests/test_classical_baselines.py -k "adjacent_range_centroid_numerically_reproduces_published_bug or pipeline_passes_vectors_for_adjacent_range_cells" -v
```

**Checks:** Power-weighted centroids of neighboring detected range cells are calculated correctly and the pipeline passes **1D** arrays to the merging function. The first test intentionally reproduces the **wrong** result when 2D arrays are provided; this is a regression demonstration, **not** approval of 2D input.

### 3.6 Noise, calibration and unique matching

```powershell
python -m pytest tests/test_classical_baselines.py -k "noise_power_reproducibility_and_seed_separation or calibration_scores_reproduce_upstream_cfar_cell_decisions or one_to_one_matching_does_not_count_duplicate_detections" -v
```

**Checks:** (1) Repeatable seeded Gaussian-noise statistics and separated seed namespaces; (2) experimental calibration scores reproduce the real CFAR cell decisions; (3) duplicate detections cannot both count as detecting the same target.

---

## 4. Full automated regression suite

```powershell
python -m pytest tests/test_classical_baselines.py -v
```

**Previous verified outcome after the three pipeline fixes:** **35 passed** (November 17, 2026). Run it after every code change. You can also discover all root-level pytest tests:

```powershell
python -m pytest -q
```

### What each named test covers

| Test name (prefix `test_` omitted) | Purpose |
|---|---|
| `lossless_preserves_every_bit_including_special_floats` | Raw/Zstd/predictive Zstd preserve exact bytes, including IEEE float special patterns and ADC16 codes. |
| `baq_error_bound_partial_block_and_stored_metadata` | BAQ quantization error remains within the expected bound; handles incomplete final blocks and includes metadata overhead. |
| `zero_blocks_and_corruption_and_signed_zero` | Handles zero-valued blocks and rejects truncated/corrupted streams; checks special float representations. |
| `decoder_works_in_fresh_process_without_codec_state` | Saved `.rbc` stream is independently decodable in a fresh Python process, without an encoder instance. |
| `noise_power_reproducibility_and_seed_separation` | Repeated seeds give repeated noise; calibration, null and target tests use distinct seed namespaces. |
| `calibration_scores_reproduce_upstream_cfar_cell_decisions` | Calibration scores agree with the upstream CFAR detection mask. |
| `known_target_detected_at_expected_range_and_doppler` | Known target is found within range/velocity tolerance. |
| `adjacent_range_centroid_numerically_reproduces_published_bug` | Documents the erroneous 2D-broadcasting centroid result. |
| `pipeline_passes_vectors_for_adjacent_range_cells` | Protects the fix: pipeline passes 1D range/power arrays. |
| `reported_power_ratio_uses_unscaled_noise_and_is_threshold_invariant` | Reported SNR stays constant when CFAR threshold changes. |
| `reported_power_ratio_is_invariant_to_small_physical_power_scale` | Reported SNR remains correct for tiny power levels. |
| `detector_rejects_invalid_threshold_for_noise_unscaling` | Zero/negative/nonfinite thresholds produce errors. |
| `one_to_one_matching_does_not_count_duplicate_detections` | Prevents double-counting one ground-truth target. |
| `adc_clipping_and_distortion_not_hidden` | Separately records clipping and error from the original float-to-ADC conversion. |
| `phase_mask_reports_zero_reconstruction_coverage` | Phase RMSE becomes `NaN` when no valid phase-comparison pairs remain. |
| `full_experiment_emits_real_streams_metrics_and_deterministic_values` | Tiny end-to-end study saves decodable streams, files and reproducible numerical outputs; refuses an existing output folder. |

Several tests are parametrized, which is why the **number of test cases (35)** exceeds the number of distinct test functions in the table.

### Reading pytest output

| Output | Meaning |
|---|---|
| `PASSED` | The specific assertion(s) in that case succeeded. |
| `FAILED` | A test ran but its expectation was not met; inspect the traceback. |
| `ERROR` | Often an import, collection, or test setup failure before the assertion runs. |
| `deselected` | Excluded by `-k`; **not** a failure. |
| `collected 0 items` | No automated tests executed; **not** a success signal. |

---

## 5. End-to-end compression smoke experiment

```powershell
python -m radar_baselines.experiment --config experiments/classical_smoke.json --output results/smoke_test_03 --save-dataset
```

> **Important:** `--output` must refer to a **new, unused directory**. If `smoke_test_03` already exists, use `smoke_test_04`, etc. `FileExistsError` is deliberate protection against overwriting prior experiments.

The experiment generates synthetic I/Q data, applies real compressed byte-stream codecs, restores the signals, processes both original and reconstructed signals, calibrates/tests false alarms, and records metrics and files.

### Configuration: `experiments/classical_smoke.json`

| Parameter | Value |
|---|---|
| Target trials per condition | 6 |
| Calibration frames | 12 |
| Independent noise-only test frames | 12 |
| Nominal SNR | `-15`, `0` dB |
| RCS | `0.25`, `4` |
| Requested Pfa | `0.01`, `0.05` |
| Source formats | `complex64`, `adc16` |
| Lossless codecs | `raw`, `zstd` level 3, `predictive_zstd` level 3 |
| Lossy codec | BAQ at 2, 4, 8 bits/component, 64 complex samples/block |

There are **8 printed completion combinations**: 2 source formats × 2 SNR values × 2 target strengths. `Completed format=... SNR=... RCS=...` means that combination finished; it does **not** certify high Pd, low Pfa, or statistical reliability.

### Inspect the outputs

```powershell
Get-ChildItem results/smoke_test_03
Get-ChildItem results/smoke_test_03/dataset
Get-ChildItem results/smoke_test_03/streams
```

Inspect aggregated results and detector calibration:

```powershell
Import-Csv results/smoke_test_03/summary.csv | Select-Object -First 10 | Format-Table -AutoSize
Import-Csv results/smoke_test_03/calibration.csv | Select-Object -First 10 | Format-Table -AutoSize
```

| Generated artifact | What it contains |
|---|---|
| `config.json` | Resolved settings, hashes, software version and provenance. |
| `results.csv` | Per-trial compression and radar detection measurements. |
| `summary.csv` | Aggregated results and Pd confidence intervals. |
| `calibration.csv` | CFAR calibration thresholds, achieved Pfa and operating-point status. |
| `null_trials.csv` | False alarms measured on separate noise-only test frames. |
| `scenes.jsonl` | Truth metadata, parameters and scene seeds. |
| `streams/*.rbc` | Examples of actual independently decodable compressed bitstreams. |
| `dataset/*.npy` | Synthetic original complex64 target scenes (with `--save-dataset`). |
| `*.png` | Generated comparison and diagnostic figures. |

---

## 6. Understanding the experimental metrics

### Compression Ratio (CR)

\[
CR=\frac{\text{original source bytes}}{\text{encoded stream bytes}}
\]

**Higher is generally better.** CR=2 means the stream occupies half the chosen source format's size. Actual stream metadata is counted, so even `raw` can have CR slightly below 1. **Important:** `complex64` uses 8 bytes per complex sample and `adc16` 4 bytes; their initial size difference is **not a compression-method improvement**.

### Bits per complex sample

\[
\text{bits/sample}=\frac{8\times\text{encoded bytes}}{\text{complex sample count}}
\]

**Lower is generally better.** Includes headers, block scales and other stored overhead.

### Mean Squared Error (MSE)

\[
MSE=\operatorname{mean}\left(|x-\hat x|^2\right)
\]

**Lower is better.** Perfect bitwise reconstruction implies MSE=0. For `adc16`, the compression reference is the **already quantized** ADC I/Q, not the original pre-ADC float signal.

### Signal-to-Quantization-Noise Ratio (SQNR)

\[
SQNR_{dB}=10\log_{10}\left(\frac{\operatorname{mean}(|x|^2)}{MSE}\right)
\]

**Higher is better.** When MSE=0, SQNR is `+inf`. High SQNR **does not necessarily imply good target detection**.

### Phase RMSE

Measures the wrapped difference between the complex phases of the source and reconstruction in **radians**. It only considers sample pairs where **both** magnitudes are above the configured noise-derived floor. **Lower is better**, but also inspect `phase_valid_samples` / `phase_eligible_samples`; otherwise a decoder that removes weak signals may misleadingly appear accurate. With zero valid pairs, RMSE is `NaN`, not zero.

### Bitwise equality

`bitwise_equal=True` means reconstructed source bytes are identical. Expected for `raw`, `zstd`, and `predictive_zstd`. Lossless coding of `adc16` cannot reverse the original ADC quantization.

### Probability of Detection (Pd)

\[
P_d=\frac{\text{correctly matched ground-truth targets}}{\text{eligible ground-truth targets}}
\]

**Higher is better at comparable Pfa.** Currently the benchmark has one target per target-present scene. Wilson 95% confidence intervals are reported, but with only **6 target trials per condition**, uncertainty is large.

### Probability of False Alarm (Pfa)

\[
P_{fa}=\frac{\text{falsely flagged eligible range cells}}{\text{eligible range cells in independent noise-only frames}}
\]

This is a **per-range-cell** false-alarm fraction *before merging detections*, not a per-frame or full 2D range-Doppler-bin probability. Lower Pfa is helpful only alongside acceptable Pd.

### Requested vs. achieved Pfa

`target_pfa` is the desired operating point; `achieved_pfa` is what the independent noise-only test actually measured. The benchmark calibrates each codec on separate noise-only frames and also evaluates a fixed original-reference threshold.

The `pfa_control_status` field can be:

- `insufficient_null_exposure` — too few expected false-alarm cells for this descriptive check.
- `within_tolerance` — observed Pfa was sufficiently close to requested Pfa under the selected tolerance.
- `outside_tolerance` — it was not.

These labels **are not a statistical guarantee** of false-alarm control, especially with short smoke tests and correlated range cells.

### Encode/decode time

Median **in-memory serial Python** encoding and decoding milliseconds, excluding disk I/O, ADC input conversion, and radar processing. Not a certification of deployment-time performance.

### ADC clipping and conversion MSE

The `adc16` reference is obtained by quantizing synthetic floating I/Q **before** compression. Clipped components and initial conversion error are reported separately so codec distortion is not confused with ADC conversion distortion.

---

## 7. Repeatable workflow after code changes

1. **Always run regression tests:**

   ```powershell
   python -m pytest tests/test_classical_baselines.py -v
   ```

2. **If you changed the generator or interactive simulation**, inspect both demos:

   ```powershell
   python radar_simulator_v2/run_demo.py raw
   python radar_simulator_v2/run_demo.py scan --seed 42
   ```

3. **If you changed codecs, calibration, the experiment runner or output code**, run a new smoke study, using a new directory:

   ```powershell
   python -m radar_baselines.experiment --config experiments/classical_smoke.json --output results/smoke_test_NEXT --save-dataset
   ```

4. **Inspect** `summary.csv`, `calibration.csv`, stored streams and plots. Do not treat smoke-test results as publication-grade Pd/Pfa estimates.

The bigger `experiments/classical_study.json` specifies **300 target trials**, **200 calibration frames**, and **300 independent null frames**, with more SNR/RCS and codec conditions. It is a larger proposed study, **not** proof of scientifically validated radar performance; validate the model, calibration exposure and metrics before drawing conclusions from it.

## 8. Fixes verified so far — November 2026

| Issue | Fix | Verification |
|---|---|---|
| Wrong range-hit centroid due to 2D array broadcasting | Pass `det_rg[:, 0]` and `x_pri_avg[:, 0]` into merger | Known-target range/Doppler test passed |
| Reported SNR changed with CFAR threshold or tiny absolute powers | Undo threshold scaling in noise estimate; remove inappropriate fixed epsilon | Threshold and low-power invariance tests passed |
| Invalid CFAR thresholds were accepted | Require positive, finite threshold | Four invalid-input tests passed |

**Last confirmed automated suite:** `35 passed`. **Last confirmed smoke execution:** all 8 format/SNR/RCS combinations completed in `results/smoke_test_02`. Actual compression/detection metric values were **not reviewed**, so no performance conclusions are claimed.

---

**Tip:** Commit this file as `TESTING_GUIDE.md` in the root of your repository, and update the regression history whenever you add or fix a test.
