# False-sharing detection: hardware-counter ML vs. an LLVM check

Pragga Paromita Paul (epd38). The project is run on the **Brooks** cluster.

Do the steps **in order**. Each step ends with **SEND BACK**: paste that output into the chat
before you start the next step.

```
fs_project/
  config/env.sh            module loads, compiler, Slurm partition   (you edit this)
  scripts/00_check_env.sh  STEP 1  inspect the node
  kernels/gen_kernels.py   180 mini-programs (15 ops x 4 types x good/bad_fs/bad_ma)
  tools/                   perf helpers: detect_events, probe_events, run_experiments
  ml/                      train_models.py (decision tree + random forest), predict.py
  phoenix/                 download/build Phoenix, make inputs, run all programs
  llvm-pass/               FSDetect.cpp (the LLVM pass), build + unit test + run scripts
  analysis/compare.py      pass vs detector tables
  jobs/*.sh                long runs (work with plain bash; also with sbatch if Slurm exists)
  results/                 every output lands here
```

---------------------------------------------------------------------------------------------

## How Brooks is used
Brooks is a course server you `ssh` into and run programs on directly. There is no Slurm
queue, so long runs go in the background with `nohup` (or inside `tmux`), and you can log out
while they run. Before a measurement run, check that nobody else is using the machine heavily
(`uptime`, `w`, `top`). Other users' jobs disturb the counters.

## STEP 0: Upload the project (on your laptop, in PowerShell)
```powershell
cd $HOME\Downloads
scp .\fs_project.zip epd38@<brooks-host>:~
ssh epd38@<brooks-host>
```
then on Brooks:
```bash
unzip -o fs_project.zip && cd fs_project
chmod +x scripts/*.sh phoenix/*.sh llvm-pass/*.sh jobs/*.sh
```

## STEP 1: Inspect the machine
```bash
cd ~/fs_project && ./scripts/00_check_env.sh
```
**SEND BACK:** `results/env_report.txt`, plus the module names you had to load.

## STEP 2: Configure and build the kernels
1. Edit `config/env.sh` with the settings agreed after Step 1 (e.g. `CC=gcc` if clang had no OpenMP).
2. On Brooks:
```bash
source config/env.sh
make kernels CC=$CC        # -> "built 180 training kernels ... (LINE=64)"
OMP_NUM_THREADS=8 kernels/bin_train/sum__f64__good   22 16
OMP_NUM_THREADS=8 kernels/bin_train/sum__f64__bad_fs 22 16
python3 tools/detect_events.py
```
**SEND BACK:** both `RESULT` lines (compare `time_s`) and the full output of `detect_events.py`.

## STEP 3: Find the modern replacement for HITM (about 10-15 min)
```bash
nohup bash jobs/step03_probe.sh > results/step03.log 2>&1 &
tail -f results/step03.log                 # Ctrl-C stops watching, not the run
```
This measures every candidate event on good, bad_fs and bad_ma kernels, then writes the final
`config/events.txt`.
**SEND BACK:** `results/step03.log`. We decide together whether the event set is good before
collecting 5400 runs.

## STEP 4: Pilot run (about 2 minutes)
```bash
python3 tools/run_experiments.py --mode train --only sum__ --repeats 1 --out results/pilot.csv
python3 -c "import pandas as p; d=p.read_csv('results/pilot.csv'); print(d.groupby(['variant','threads'])[['time_s']].median())"
```
**SEND BACK:** the printed table and the "elapsed / remaining" line.

## STEP 5: Full training dataset (about 1 to 3 hours)
```bash
nohup bash jobs/step05_train.sh > results/step05.log 2>&1 &
tail -f results/step05.log
```
You can log out; it keeps running. If it stops for any reason, start the same command again;
finished runs are skipped.
**SEND BACK:** the last 5 lines of `results/step05.log` and `wc -l results/train_runs.csv`.

## STEP 6: Train the decision tree and the random forest
```bash
python3 ml/train_models.py
```
Outputs: `results/ml_report.txt`, `tree.png`, `tree.txt`, `feature_importance.png`, `confusion_*.png`.
**SEND BACK:** `results/ml_report.txt`.

## STEP 7: Phoenix (all programs)
```bash
./phoenix/setup_phoenix.sh                 # needs internet (git clone)
python3 phoenix/gen_inputs.py              # about 400 MB of synthetic inputs
nohup bash jobs/step07_phoenix.sh > results/step07.log 2>&1 &
```
**SEND BACK:** the tail of `setup_phoenix.sh` (the list of executables) and `results/step07.log`. If an app prints a usage message, we fix its arguments in `phoenix/apps.csv`.

## STEP 8: Build and unit-test the LLVM pass
```bash
./llvm-pass/build.sh
./llvm-pass/run_unit_test.sh
```
The unit test has 8 hand-written cases with known answers.
**SEND BACK:** the complete output. If the build fails, the compiler error is enough;
LLVM's API changes between versions, and I'll adjust the code for yours.

## STEP 9: Part B: the pass at -O0/-O2/-O3 and the detector on the same builds
```bash
./llvm-pass/run_pass_kernels.sh
./llvm-pass/run_pass_phoenix.sh
nohup bash jobs/step09_partb.sh > results/step09.log 2>&1 &
```
**SEND BACK:** the last lines of both scripts and of `results/step09.log`.

## STEP 10: Comparison tables
```bash
python3 analysis/compare.py
```
**SEND BACK:** `results/comparison_summary.txt`. From it we write the results section and the
explanations of each disagreement.

---------------------------------------------------------------------------------------------

## Where each instructor comment is handled
| Comment | Where |
|---|---|
| Line size need not be 64 B | `LINE` is read from `/sys/.../coherency_line_size`; kernels use `-DLINE`; pass uses `-fs-line-size` |
| Only writes cause the problem | every kernel update writes its slot each iteration; the pass looks only at stores |
| HITM was Westmere-only | `detect_events.py` and `probe_events.py` find and test the modern equivalent |
| 100+ kernels | `gen_kernels.py`: 180 kernels |
| Random forest comparison | `train_models.py` trains and evaluates both |
| Test on all Phoenix programs | `run_phoenix.py` runs every executable (MapReduce, pthread, seq) |
| Optimization levels | Part B uses -O0, -O2, -O3 |
| Pass heuristic | documented at the top of `llvm-pass/FSDetect.cpp` |
| Conservative pass, flags where no FS exists | conservative vs strict counts; disagreements are classified in `compare.py` |
| Is Phoenix still available | `github.com/kozyraki/phoenix`; inputs are generated synthetically |
| perf doesn't normalise by instructions | `ml/features.py` divides each event by instructions |

## Extra evaluation (worth stating in the report)
Besides the paper's 10-fold CV, `train_models.py` runs **grouped** CV: every run of a held-out
program is unseen during training. Repeated runs of the same kernel look almost identical, so
plain 10-fold CV can make accuracy look better than it is.

---------------------------------------------------------------------------------------------

## Final configuration used for the results (Brooks, AMD EPYC 7V13 / Zen 3)
- Events (`config/events.txt`): instructions, cycles, l2_request_g1.rd_blk_x,
  ls_dmnd_fills_from_sys.int_cache, ls_mab_alloc.stores
  (5 events: the NMI watchdog uses one of Zen 3's 6 counters, so every event is counted 100%).
- Phoenix: after `phoenix/setup_phoenix.sh`, apply our changes and rebuild:
  `git -C third_party/phoenix apply ../../phoenix/phoenix-changes.patch && make -C third_party/phoenix/phoenix-2.0`
  (adds -fcommon, and lets the -pthread programs take a thread count from FS_NTHREADS).
- LLVM 14 needs the plugin loaded twice (`-load=... -load-pass-plugin=...`) so `-fs-line-size` is accepted.
- All measured data and model outputs are in `results/` and `models/`.

## Use of AI
The 180 training kernels were generated with AI assistance from a parameterized template, as suggested
by the instructor. The experiment scripts and the LLVM pass were also developed with an AI assistant.
All experiments were run and checked on Brooks.
