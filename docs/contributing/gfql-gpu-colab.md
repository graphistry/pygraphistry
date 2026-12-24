# Running the GFQL GPU engines (local GPU or a free Colab T4)

Who this is for: people and coding agents alike; it is a reference page linked from `CONTRIBUTING.md` (people) and `.agents/skills/contribute/SKILL.md` (agents).

GFQL has two GPU engines, cuDF (`engine="cudf"`) and polars-gpu (`engine="polars-gpu"`). Run the CPU tests on pandas and Polars. Choose an issue you can reproduce and test. For a GPU-specific change, run a focused check on each affected GPU engine before requesting review. Report the device, Python and library versions, command, before and after results and skips. A CPU mock or a skipped GPU test alone cannot establish GPU behavior. If access falls through, keep the PR in draft and ask for help. CPU issues are a good starting point without GPU access. [Google Colab](https://colab.research.google.com/faq.html) and [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) offer free GPU access subject to availability and quotas. Other GPU platforms work too. Check runtime compatibility first. No purchase is expected.

The tests pick an engine through two environment variables: `TEST_CUDF=1` enables the cuDF cases and `TEST_POLARS_GPU=1` the polars-gpu cases (a GPU case skips when the engine cannot be imported, and the cases that read these variables skip when they are unset). `./bin/check-gfql.sh --cudf --polars-gpu` sets them for you.

## You have a GPU

Install RAPIDS for your CUDA version (the [RAPIDS install selector](https://docs.rapids.ai/install/) gives the command), plus `cudf-polars` for polars-gpu; the `cudf` and `cudf-polars` versions must match. Then:

```bash
pip install -e ".[test,polars]"
./bin/check-gfql.sh --no-lint --changed --cudf --polars-gpu
```

`--changed` runs only the test files you added or changed; drop it to run the whole GFQL test tree. Docker users: `./docker/test-gpu-local.sh` runs the GPU test image.

## You do not have a GPU: a free Colab T4

1. Get a GPU runtime with RAPIDS. NVIDIA maintains those steps, so follow the current [RAPIDS on Colab page](https://docs.nvidia.com/datascience/deployment/latest/platforms/colab/) instead of a copy here. Then check what the runtime has:

   ```python
   !nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
   !pip list 2>/dev/null | grep -iE '^(cudf|cudf-polars|polars|pandas|pytest)'
   ```

   - No GPU line: the runtime is CPU-only; go back to the NVIDIA page.
   - "No backend with GPU available": the free tier is out of capacity. Decline the CPU fallback and reconnect after a minute or two.
   - `cudf` and `cudf-polars` already listed with the same version: install nothing more from that page. Colab preinstalls a matched RAPIDS and Polars set; installing another RAPIDS release next to it breaks the match.

2. Install your branch or pull request. Replace `1234` with the pull request number; it works for forks too, because GitHub publishes every pull request under `pull/<number>/head` on the main repository. For a branch, fetch the branch name instead.

   ```python
   !git clone -q https://github.com/graphistry/pygraphistry.git /content/pyg
   %cd /content/pyg
   !git fetch -q origin pull/1234/head:pr && git switch -q pr && git log --oneline -1
   !pip install -q --no-deps -e .
   ```

   `--no-deps` keeps pip from replacing the preinstalled RAPIDS, Polars and pandas builds; Colab already has what PyGraphistry needs. Check that Python imports your clone, and restart the runtime first if `graphistry` was imported earlier:

   ```python
   !python -c "import graphistry; print(graphistry.__version__, graphistry.__file__)"
   ```

   To use a pull request without running its tests, one line is enough: `!pip install -q --no-deps "git+https://github.com/graphistry/pygraphistry@refs/pull/1234/head"`.

3. Run the tests for your change on the GPU engines. A Colab cell blocks until its command exits (`!cmd &` too) and the free runtime has two CPU cores, so start a long run detached and read its log from another cell:

   ```python
   import subprocess
   subprocess.Popen(
       "TEST_CUDF=1 TEST_POLARS_GPU=1 python -m pytest -q -p no:cacheprovider -rxX "
       "graphistry/tests/compute/gfql/test_my_change.py > /content/t.log 2>&1",
       shell=True, cwd="/content/pyg", start_new_session=True)
   ```

   ```python
   !tail -n 8 /content/t.log; pgrep -f pytest | wc -l
   ```

   The run is done when the log ends with the pytest summary line. `./bin/check-gfql.sh --no-lint --changed --cudf --polars-gpu` is the wider route; it was not checked on Colab, and it also runs the whole Polars lane, which is slow on two cores.

4. Copy the summary line, the GPU model and the `cudf` and `polars` versions from step 1 into the "Engines tested" part of your pull request. If every GPU case shows `s` (skipped), the GPU engines did not run.

Notes:

- Checked on a free Colab T4 on 2026-11-30 (Python 3.13, preinstalled `cudf` and `cudf-polars` 26.6, `polars` 1.35): one GFQL test module with about 2,700 cases across all four engines took 17 minutes. Colab changes its image often; if a step here stops working, tell us in the pull request.
- A T4 has 16 GB; if a test runs out of memory, narrow the selection with `-k name`.
- Someone else's pull request is untrusted code. Reviewers: follow the `screen-untrusted` skill before installing it, and do not mount Drive or add secrets in that runtime.
