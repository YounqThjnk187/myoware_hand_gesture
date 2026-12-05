# DS1 Research Track B — Kaggle → Raspberry Pi 4
Version 1.1 | Proposed protocol | 2026-11-29

## 1. Objective and source
- Dataset: https://www.kaggle.com/datasets/cinthyazuniga/ds1-emg-signals-average
- Paper: Zúñiga-Castillo et al., *SurfaceEMG Datasets for Hand Gesture Recognition Under Constant and Three-Level Force Conditions*, Data 2025, https://doi.org/10.3390/data10120194.
- DS1 reported 20 subjects, 5 gestures, 20 repetitions per subject/gesture, 3 channels, 1000 Hz, 4500 samples per trial. The Kaggle file listing and array schemas could not be directly inspected. Mov1 = fist, Mov3 = rest; verify the remaining label names and channel order from source before assigning them. Verify dataset version/license before exporting or sharing excerpts.
- Research questions: which channel subsets preserve performance; how window size affects performance; which lightweight model provides a reasonable accuracy/latency trade-off on Raspberry Pi 4; how well the method generalizes to unseen participants.

## 2. Deliverables and acceptance
| Stage | Work | Evidence / acceptance |
|---|---|---|
| B01 | Audit source | file list, array keys/shapes, units, signal type, channel/label mapping, source SHA-256, license; no inferred subject IDs |
| B02 | Split | trial-disjoint exploratory; 12/4/4 subject-disjoint primary only with verified mapping; no overlapping trials or subjects across applicable splits |
| B03 | EDA/QC | plots and training-only RMS/flat checks; document missing/duplicate trials, no hidden deletion |
| B04 | Baseline / ablation | LR, LinearSVM, RF × 7 subsets at 200/50 ms; optional 100/300 ms with 3 channels; validation-only choice; test once per locked configuration |
| B05 | Export | test metrics, confusion matrix, split manifest, versions, config, model, prediction references and replay subset, SHA-256 |
| B06 | Pi deployment | model load, dependency/integrity checks, 100% prediction parity and numeric feature parity; otherwise investigate |
| B07 | Pi benchmark | 3 × 1000 batch-1 inferences, 50 warmups each, one thread, temperature/throttling, CPU, peak RSS, raw latency CSV; report failures |
| B08 | Replay | 10 held-out trials, pace at nominal 1000 Hz, feature + inference timings, hop-budget misses; no real acquisition claim |
| B09 | Compare A/B | match feature definitions/window duration/metrics and evaluation unit; do not rank unlike tasks by accuracy alone |
| B10 | Hardware gate | bench test before human connection, confirm electrical isolation/source/sensor mode/units/rate and approvals; record separate protocol |

Suggested schedule: session 1 B01–B02; session 2 B03–B04; session 3 B05; session 4 B06–B07; session 5 B08–B09. B10 depends on safety approval, not a fixed deadline.

## 3. Kaggle instructions
1. Create notebook → File → Import Notebook (UI names may vary) → choose `DS1_Kaggle_Research.ipynb`; add the exact DS1 dataset as Input. CPU accelerator sufficient; no GPU required.
2. Run setup and inventory cells. Inspect actual files. If unique dense `Mov1`…`Mov5` MAT/NPY files or `EMG_DB` MAT/NPY exist, auto-discovery works. Otherwise edit `ROOT`, `FILES`, `KEYS` explicitly. HDF5 MAT v7.3 needs exact dataset key. Cell/struct, flattened CSV, TDMS and pre-windowed data require a schema-specific adapter, not arbitrary reshaping. Confirm ordering and permission to export selected test signals. Then set `SCHEMA_AND_EXPORT_REVIEWED=True`.
3. `MODE='trial'` is exploratory only. For primary results supply `trial_subject_map.csv` with `trial_id,subject_id`, 2000 rows, verified against original source. IDs `Mov1_000` ... `Mov5_399` are array positions. `MAPPING_EVIDENCE` is a real source/method/review record; no made-up mapping. Set `MODE='subject'` and `SUBJECT_CSV` to the input path. Counts check does not prove identities correct. Do not infer from blocks of 20 without proof.
4. Run remaining cells. Select sensitivity setting before evaluating test. Output folder has unique run name; download `ds1_trial_...zip` or `ds1_subject_...zip` from Kaggle output. Model selected on validation from fixed 200 ms configurations. Test results for all planned configs are descriptive, not a second selection. If you already inspected the same test set during prior exploration, disclose this; use a fresh untouched holdout for confirmatory work.
5. Archive the notebook version, outputs and actual Kaggle dataset version. Exported model is trained on train partition only, not re-fit on validation, so exported reference predictions correspond to exactly evaluated model.

## 4. Raspberry Pi 4 (64-bit Raspberry Pi OS recommended)
On your own computer, after downloading Kaggle output, use USB or SCP. Replace placeholders with actual values, not literal strings. SSH must already be enabled if using SCP.
```bash
scp ds1_subject_YYYYMMDDTHHMMSSZ.zip YOUR_PI_USER@YOUR_PI_IP:~/
# For exploratory output substitute the actual ds1_trial_...zip name.
```
On the Pi:
```bash
uname -m
getconf LONG_BIT
cat /etc/os-release
python3 --version
free -h
sudo apt update
sudo apt install -y python3-venv python3-pip unzip
mkdir -p ~/semg_ds1
unzip ~/ds1_subject_YYYYMMDDTHHMMSSZ.zip -d ~/semg_ds1/run01
cd ~/semg_ds1/run01/ds1_bundle
sha256sum -c SHA256SUMS
cat model_config.json
cat requirements.txt
# Compare Python version in config to Python interpreter; same major/minor required, same patch recommended.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python pi_run.py inspect --out ../pi_results
python pi_run.py verify --out ../pi_results
python pi_run.py bench --out ../pi_results --runs 1000 --repeat 3 --warmup 50 --threads 1
python pi_run.py replay --out ../pi_results --trials 10 --threads 1
# Optional throughput-only replay, distinct output folder:
python pi_run.py replay --out ../pi_results_unpaced --trials 10 --unpaced
vcgencmd measure_temp
vcgencmd get_throttled
python -m pip freeze > ../pi_results/pip_freeze.txt
uname -a > ../pi_results/uname.txt
cd ..
zip -r pi_results.zip pi_results
```
If `zip` is unavailable use `sudo apt install zip` or `tar -czf pi_results.tar.gz pi_results`. To copy results back run SCP on your computer with actual user/IP. No credentials in source files.

**Version mismatch / no compatible ARM wheel:** do not blindly use latest scikit-learn or bypass the check. Choose a Python version and exact NumPy/SciPy/sklearn/joblib/threadpoolctl versions supported by both environments; install before importing in Kaggle (restart session if needed), train and export again. Prefer an existing supported Python interpreter; do not replace system Python. `--only-binary=:all:` deliberately fails instead of compiling a huge package. Use only trusted joblib files: loading can execute arbitrary Python; SHA-256 detects corruption, not malicious origin.

## 5. Benchmark interpretation
- `inspect.json`: load time (one run, potentially cached), type, model bytes, config and system info.
- `verify.json`: held-out window accuracy, balanced accuracy, macro F1, prediction parity and numeric feature parity on first replay trial. Parity is necessary for portability, not independent validation.
- `bench.json`, `bench_latency.csv`: batch-1 predict only (includes scaling if Pipeline), per-repeat mean/median/p95/p99/max, throughput, process CPU. Peak process RSS in MiB includes interpreter, libraries, test data, model; not model-only RAM. Temperature/throttling before/after via vcgencmd if available. Linux only for RSS units. CPU usage is process-level, may exceed 100% with multiple threads.
- `replay.json`, `replay.csv`: window feature + predict compute latency and completion lag versus simulated window-ready time; deadline miss means finish more than one hop after ready. No serial, ADC, actual sensor timing, true onset, plotting or smoothing; trial gaps reset schedule. `--unpaced` is throughput only, no deadline assessment. Do not add window length to compute latency and call it measured end-to-end onset latency.
- Proposed gate: 100% parity, no unhandled errors, p95 compute < 50 ms (hop), report deadline misses and all tails; no approved accuracy threshold yet. Repeat under comparable power/cooling and idle load, log governor/temperature. A 200 ms window is context duration, not measured latency from actual gesture onset.

## 6. Parallel comparison and scientific limits
Use 200 ms window, 50 ms hop, same time-domain features (WL normalized by N−1, not raw WL), same primary metrics, model settings, seeds, batch size, thread limit, hardware/environment. DS1 has three channels, Ozdemir has four; enumerate available subsets. Label and channel semantics are different; do not treat same channel number as same muscle. Compare within-dataset ablations and computational trade-off; cross-dataset transfer requires verified gesture intersection, channel/placement, signal type, units, resampling/filtering and separate target test split. No pooled scores or claimed generalization to MyoWare without independent evidence. Four held-out subjects are few: report per-subject results, variability, limitations; overlapping windows are not independent samples. Do not claim novelty without literature review.

## 7. Verification status
- Notebook JSON schema validated; synthetic miniature dataset tested through split, train, export, inspect, verify, bench and unpaced replay in Linux container (not Kaggle/Pi). No real dataset metric generated.
- Dense MAT/NPY loader expects full paper-reported shape, does not support all possible actual Kaggle file types. Subject mapping and signal provenance remain blockers.
- Project safety and ethics protocol remains unapproved; no human connection in this kit. No update made to project RESULTS_LOG or TASK_TRACKER.


## 8. v1.1 – Model bundle compatibility
Every inference script uses `bundle = joblib.load(...)` then `model = bundle["model"] if isinstance(bundle, dict) else bundle`. All estimator methods use `model`. `pi_run.py` accepts either storage format; external config, reference arrays and SHA256SUMS are still required. The training/export algorithm and estimator-only export are unchanged. Do not replace a model in a deployment bundle and reuse unrelated reference data or hashes. Generate a new matched export instead. The default bundle path now also supports running from inside `ds1_bundle`, as shown above.

Standalone scripts in `standalone/` reproduce the earlier chat examples; use these if you only have the model file. Copy them next to your trusted `gesture_model.joblib` and install dependencies matching training (`numpy`, `pandas`, `scikit-learn`, `joblib`, `scipy`, `psutil`, `matplotlib`). Run `python inspect_model.py`, `python test_prediction.py`, `python benchmark_model.py` (or `python benchmark.py`), and `python evaluate_model.py` (requires aligned held-out `X_test.csv` and `y_test.csv`). Synthetic inputs are for smoke/compute tests only. Any external scaler or label encoder must be integrated according to the original training contract; these scripts do not guess metadata semantics. Do not load untrusted Joblib files.
