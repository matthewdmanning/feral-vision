# Test writing and review

Use this guide when writing or reviewing Python tests, test fixtures, or model
examples. Keep test data guidance here rather than in the general data guide.

## Running tests

Run pytest through `uv run`, which puts `.venv/bin` on `PATH`. The DVC
registration tests call the `dvc` command; with `.venv/bin/python -m pytest`
alone they fail with `No such file or directory: 'dvc'`.

The full suite runs only in GitHub checks. Agents must not run it in a session,
including through `tools/validate_ci.sh`. For reference, the user's command to
run it in parallel, as the quality workflow does, is:

```bash
OMP_NUM_THREADS=1 uv run --frozen pytest -q -m "not as_needed and not future" -n auto --dist worksteal
```

Tests that need an MLflow store use the `mlflow_database_uri` fixture. It copies
one prepared database instead of running the schema migrations in every test.

Mark a test `as_needed` when it takes several seconds. No GitHub Actions
workflow runs these tests. Only the user runs them; agents must not, and no
change needs them to pass before publishing. Plain `pytest` skips them, but a
`-m` option replaces that default, so add `and not as_needed and not future` to
any other marker expression. The user's command is:

```bash
uv run --frozen pytest -q -m as_needed
```

Mark a test `future` when it covers a feature that is not supported yet. No
workflow or command runs these tests. Distillation is a future feature: do not
write tests for it, and label its code with a `FUTURE` comment.

## Terraform test boundary

Terraform test files exist solely in [`feral-vision/terraform/tests/`](../../feral-vision/terraform/tests/).
Keep all `*.tftest.hcl` files, Terraform test fixtures, and Terraform test
support there. Do not place Terraform tests under `tests/`, `src/`, or a
Terraform module directory.

Python tests and fixtures remain under [`tests/`](../../tests/) and test Python
code under [`src/`](../../src/). The Python test tree and Terraform test tree
are completely separate: do not mix their files, fixtures, runners, or test
conventions.

Before writing or reviewing Python tests, search the official pytest
documentation for current best practices relevant to the change and apply
them. Use the official
[good integration practices](https://docs.pytest.org/en/stable/explanation/goodpractices.html),
[fixture guidance](https://docs.pytest.org/en/stable/how-to/fixtures.html), and
[monkeypatch guidance](https://docs.pytest.org/en/stable/how-to/monkeypatch.html).

Use function-scoped fixtures by default, `tmp_path` for isolated filesystem
state, and `monkeypatch` or a context manager for changes that must be undone.
Pair state changes with teardown and keep fixtures focused. Parameterize
meaningful input variations instead of copying tests.

Check the packages under test for public testing assets and local integration
tools before building stand-ins. Use real library objects where practical.
Prefer the tests that the library itself uses: follow their structure, and
compare results with an official implementation instead of hand-computed values.
For example, `tests/test_image_fit.py` follows TorchVision's
[v2 transform tests](https://github.com/pytorch/vision/blob/v0.27.1/test/test_transforms_v2.py)
and checks padding against Ultralytics' `LetterBox`. Run image operations for
real on small images; do not mock them.

When a mock is needed, use the library's official one first, such as
`torchvision.datasets.FakeData`. Otherwise use [unittest.mock autospeccing](https://docs.python.org/3/library/unittest.mock.html#autospeccing)
against the real API and patch where the dependency is looked up. Use
`side_effect` for injected failures and `torch.testing.assert_close` for tensor
comparisons. Keep tests focused on observable project behavior; avoid tests
that only reproduce implementation steps.

For Google Cloud code, do not hand-write mocks of cloud resources. Use the
official client mocks, the Cloud Storage testbench, or opt-in live tests. See
[Google Cloud test sources](../external_refs/2026-12-14-google-cloud-test-sources.md).

For `googleapiclient` code, pass `HttpMockSequence` to `create_service`. For
`google.cloud.storage` code, use the real client and answer its HTTP requests
with [`responses`](https://github.com/getsentry/responses).

For training-module and source-adapter contract tests, mock model/data retrieval
through upstream APIs. Verify this module's calls, handoffs, and output contracts
without downloading external models or datasets or re-testing upstream retrieval.

For models, test the contract only: the type, size, and dimensions of the input
and the output. Mock the real model class. Do not test the values,
accuracy, or internals of official libraries. Production models need a GPU, so
run them only when the user asks.

Always use 2D data when writing tests or examples of models. Never use 1D or
flat inputs. Dataset fixtures must follow the canonical `images/` and
`annotations/` layout when those directories are required by the code under
test.
