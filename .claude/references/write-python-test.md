# write-python-test — feral-segmentor project rules

Read the `write-python-test` skill first. Everything below refines one of its general
rules into concrete, this-repo-only guidance: real fixture names, real config paths,
real commands. Each heading names the general rule it sharpens.

---

## Fixture Hierarchy

Refines **Fixture Hierarchy**. These are the real fixtures in `tests/conftest.py`:

| What you need | Use |
|---|---|
| Real images / annotations | `fixture_dataset_root` or `fixture_dataset` from `conftest.py` |
| Forward pass through a model | `mock_model` from `conftest.py` — avoids downloading weights |
| Tensors / logits / batches | `image_tensor`, `batch_image_tensor`, `logits_tensor`, etc. from `conftest.py` |

## Parametrize from real config variants

Refines **Parametrize Rule**. This project has real registered variants for training
sub-components under `conf/train/optim/*.yaml`, `conf/train/scheduler/*.yaml`, and
`conf/train/loss_fn/*.yaml`. When a test parametrizes over "which optimizer" or "which
loss," pull `_target_` values from those files rather than inventing arbitrary
`torch.optim.*`/`torch.nn.*` classes — it keeps coverage aligned with what's actually
selectable at runtime.

## Loop and Iteration Counts — the Trainer contract

Refines **Loop and Iteration Counts**. `Trainer.fit(dataloader, val_dataset=None)`
returns a `history` dict with a `"train_loss"` list and a `"best_loss"` float (plus one
list per validation metric key, if `_validate` returns any). Two epochs is enough to
prove the loop runs per-epoch side effects (scheduler stepping, best-checkpoint
comparison) more than once:

```python
params_before = [p.clone() for p in model.parameters()]
history = trainer.fit(dataloader)  # cfg.train.epochs == 2
assert all(math.isfinite(loss) for loss in history["train_loss"])
assert any(
    not torch.equal(before, after)
    for before, after in zip(params_before, model.parameters())
)
```

## Error-Path Testing — DatasetSource

Refines **Error-Path Testing**. `DatasetSource` raises `FileNotFoundError` when an
image has no matching annotation by stem:

```python
with pytest.raises(FileNotFoundError, match="orphan"):
    DatasetSource(tmp_path)
```

## In-Memory Mock Pattern — DatasetSource

Refines **In-Memory Mock Pattern**. `DatasetSource`'s interface is `__len__` +
`load(index) -> (image, annotations)`:

```python
class _MockSource:
    """In-memory stand-in for DatasetSource — no filesystem needed."""

    def __init__(self, n: int = 4, h: int = 8, w: int = 8):
        self._n, self._h, self._w = n, h, w

    def __len__(self) -> int:
        return self._n

    def load(self, index: int) -> tuple[torch.Tensor, list]:
        img = torch.full((3, self._h, self._w), index, dtype=torch.uint8)
        return img, []
```

## Hydra Config Helpers

Refines **Config-Driven Construction**. For Hydra instantiation tests, use
`initialize/compose` and register configs with `autouse=True`:

```python
@pytest.fixture(autouse=True)
def _registered():
    register_configs()

@pytest.fixture
def cfg():
    with initialize(version_base=None, config_path="../conf"):
        return compose(config_name="config")
```

When production code turns `cfg` into a live object through a builder — e.g.
`build_optimizer(params, cfg.train.optim)` calling
`hydra.utils.instantiate(cfg_optim)(params)` — check the actual YAML
(`conf/train/optim/*.yaml`) for the real keys (`_target_`, `_partial_`, kwargs) before
writing the test cfg by hand, and call the real builder:

```python
# Bad — object built by hand; cfg is a disconnected float that nothing reads
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
cfg = SimpleNamespace(train=SimpleNamespace(epochs=2, lr=0.05))

# Good — cfg mirrors the real schema; the real builder turns it into the object
cfg = OmegaConf.create({
    "train": {
        "epochs": 2,
        "optim": {"_target_": "torch.optim.Adam", "_partial_": True, "lr": 0.05},
    }
})
optimizer = build_optimizer(model.parameters(), cfg.train.optim)
```

## Running Tests

Refines **Running Tests**. Always use `python -m pytest` on Windows — `uv run pytest`
fails due to trampoline canonicalization. Agents must not run the full suite; it
runs only in GitHub checks:

```bash
# Single file, verbose
uv run python -m pytest tests/test_foo.py -v

# Single test
uv run python -m pytest tests/test_foo.py::test_specific_case -v
```
