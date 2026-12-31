# GPU contributions and reproducible runs

## Before opening a PR

A change to cuGraph, cuDF, CUDA or Polars GPU behavior needs a contributor run
on a compatible GPU before opening even a draft. This includes dispatch, dtype
handling, GPU-only error paths and performance changes. Apply this rule to the
behavior, regardless of filenames. For bug fixes, show the failure on the base
and the passing result on your branch with the same fixture. For new features,
show an independent expected answer and a nearby control. For optimizations,
also measure the changed path and two unaffected cases on both revisions.

If you lack access, say so on the issue. A separate pandas or Polars CPU
reference, small public graph, independent oracle, reproducible failing case
or test preparation is welcome. Keep it independently useful and avoid
untested GPU implementation changes or claims. Existing code that also runs
on GPUs does not by itself make a CPU-only fix a GPU implementation.

Reviewers stop GPU implementation review when this evidence is absent. Supply
the missing run or narrow the scope. Try Colab or Kaggle below and share any
setup problems in [#3165](https://github.com/graphistry/pygraphistry/issues/3165).
Please reply within about a week, even if quotas block your run.
Unsupported PRs may then be closed and
reopened with evidence. Maintainers expand coverage across devices, workloads
and versions after the author baseline. For an older submission explicitly
invited without hardware, a maintainer who already reproduced the change on
a GPU can own the remaining bounded repair and credit the contributor.

## Pick a runtime

- **Local or hosted NVIDIA GPU.** Check the [RAPIDS platform matrix](https://docs.rapids.ai/platform-support/)
  and [install selector](https://docs.rapids.ai/install/) for the actual driver,
  Python and CUDA combination. Include cuGraph for graph algorithms. For
  Polars GPU use a compatible cudf-polars and Polars pair. Verify the imports.
- **[Colab](https://research.google.com/colaboratory/faq.html).** Choose a GPU
  in Change runtime type. Free capacity, GPU model and installed libraries
  vary. Follow [NVIDIA's Colab setup](https://docs.nvidia.com/datascience/deployment/latest/platforms/colab/).
  Use the interactive notebook. An agent can prepare cells for you to inspect
  and run. A CPU allocation does not satisfy the gate.
- **[Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).** If your
  account has free accelerator quota, choose GPU and verify it in the session.
  For agent-assisted work, prepare a private notebook. With your permission,
  the [official CLI](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/kernels.md)
  can submit it with `kaggle kernels push -p DIR`, check it with
  `kaggle kernels status OWNER/SLUG` and fetch saved output with
  `kaggle kernels output OWNER/SLUG -p OUTPUT`. Set `is_private` and
  `enable_gpu` to true in kernel metadata. Verify the accelerator and
  package versions in the actual run. Keep authentication outside the notebook.
- **[Hugging Face ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu).**
  A quota for using an existing Space does not provide a general RAPIDS
  notebook. Use only if you have an environment that runs your exact code
  and can return the evidence below. We have not validated this route.

## Run your own revision

Use public synthetic data. Do not attach cloud drives, credentials or private
workloads. Reviewers must screen external content and use the project's
isolated test protocol. These setup commands are for authors testing their
own reviewed code. In notebooks use a shell cell in a writable directory.
Replace the URL and SHA with your public fork and full commit.

```bash
set -eu
nvidia-smi
git clone https://github.com/OWNER/pygraphistry.git pyg
cd pyg
git checkout --detach FULL_SHA
git rev-parse HEAD
python -m pip install -e ".[test,polars]"
python -m pip check
python -c 'import graphistry; print(graphistry.__file__)'
```

Check that the installation preserved compatible RAPIDS packages. Restart
the Python session after package changes. If the runtime already supplies
all dependencies, use `--no-deps` for the editable install and verify them.
Use separate clean runtimes or checkouts for base and head. Record the base
SHA as well. A coding agent can prepare the fixture and compare saved output.
Never let it infer a pass from package imports or an idle GPU.

## Connected cuGraph smoke test

Run this cell after setup. It checks an actual directed BFS in cuGraph and
through PyGraphistry. It is a runtime check only. It cannot establish that
a singleton fix, weighted algorithm or other changed path works.

```python
import sys
import cupy as cp
import cudf
import cugraph
import graphistry

device = cp.cuda.Device()
print("Python", sys.version.split()[0], "GPU", cp.cuda.runtime.getDeviceProperties(device.id)["name"])
print("CUDA runtime", cp.cuda.runtime.runtimeGetVersion(), "driver API", cp.cuda.runtime.driverGetVersion())
print("cuDF", cudf.__version__, "cuGraph", cugraph.__version__)
print("PyGraphistry", graphistry.__file__)
edges = cudf.DataFrame({"s": [0, 1, 0], "d": [1, 2, 3]})
graph = cugraph.Graph(directed=True)
graph.from_cudf_edgelist(edges, source="s", destination="d")
raw = cugraph.bfs(graph, start=0)
assert isinstance(raw, cudf.DataFrame)
expected = {0: 0, 1: 1, 2: 2, 3: 1}
assert raw.set_index("vertex").distance.to_pandas().to_dict() == expected
nodes = cudf.DataFrame({"id": [0, 1, 2, 3]})
g = graphistry.nodes(nodes, "id").edges(edges, "s", "d")
out = g.compute_cugraph("bfs", directed=True, params={"start": 0}, out_col="hops")._nodes
device.synchronize()
assert isinstance(out, cudf.DataFrame) and len(out) == 4
assert out.set_index("id").hops.to_pandas().to_dict() == expected
print("PASS cuGraph and PyGraphistry BFS", expected)
```

Expected distances are 0, 1, 2 and 1 for vertices 0 through 3. This cell
passed on an NVIDIA GB10 with Python 3.13.18, cuDF 26.10.02 and cuGraph
26.10.00. The connected control also passed on a revision whose isolated
source cases still failed. Always run the actual regression next.

## Run the changed path and report evidence

Use the applicable flags and replace the test selector with your test.

```bash
TEST_CUDF=1 TEST_POLARS_GPU=1 python -m pytest -vv -rs path/to/test.py::test_name
```

For GFQL, expand with `./bin/check-gfql.sh --no-lint --changed --cudf --polars-gpu`.
Plugin changes require their own targeted tests. Check that GPU cases were
collected and executed. Mocks and refusal tests can supplement a real run.
For a short circuit, test the edge case and a connected case that exercises
the backend. For Polars GPU use strict execution such as
`collect(engine=pl.GPUEngine(raise_on_fail=True))` on a supported lazy plan
and prove the product route used that engine. An unsupported plan is a
refusal, not a successful GPU computation.

Paste the following into your PR with private details removed.

```text
Base SHA / tested head SHA / GPU model / Python / CUDA / driver / library versions
Fixture and independent expected output
Exact commands and backend engagement evidence
Base actual / head actual / unaffected control
Passed / failed / skipped with reasons
Hot paths: data size, warmup, repetitions, synchronized before/after timings
Remaining limitations
```

Re-run affected cases after code changes. If the GPU runtime is unavailable,
keep the implementation off the review queue until the evidence exists.

Leave a short note on your PR or issue about what helped you get a GPU run
working. Include the runtime, package versions, a command or notebook cell
that worked, and any setup or quota problem you solved. A failed attempt
is useful too. Share reusable tips in [#3165](https://github.com/graphistry/pygraphistry/issues/3165)
so the next contributor can pick up where you left off. Remove credentials,
private paths, account identifiers and private data first. Keep the actual
base and head results on the PR.
