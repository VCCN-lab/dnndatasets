# dnndatasets Test Suite

This directory holds the pytest suite for dnndatasets: unit tests that
run offline, and integration tests that download real data.

## Layout

- **`conftest.py`**: shared fixtures, including the temporary download
  and Hugging Face cache directories used by the integration tests,
  and the stand-ins for the Hub API and a Hugging Face split.
- **`test_vision_*.py`, `test_audition_*.py`, `test_video_datasets.py`**:
  one dataset's downloader, subset configuration and metadata each.
- **`test_dataset_contracts.py`**: what every downloader answers alike,
  parametrised with one parameter set per implementation: the
  directory a selection is written to, the rebuild of a generic
  subset configuration, and the dataset description.
- **`test_integration_*.py`**: downloads of real data (marked
  `integration`), shared across datasets in `test_integration_common.py`
  and per dataset in the others.
- **The remaining `test_*.py` files**: the shared machinery, such as the
  base classes, configuration, naming, split and quota arithmetic, item
  selection and exclusion, provenance, citations, the BIDS-inspired
  layout, verification, the command line tool and the diagnostics.

## Running Tests

Install the environment CI uses once:

```bash
uv sync --locked --extra dev --extra torch
```

### Unit tests

This is the command CI runs:

```bash
uv run --no-sync pytest tests/ -m "not integration"
```

### Integration tests

Integration tests run sequentially and print download progress and
cleanup information; `-s` shows that output:

```bash
# All integration tests
uv run --no-sync pytest tests/ -m integration -v -s

# One integration test file
uv run --no-sync pytest tests/test_integration_food101.py -v -s
```

## Test Markers

- **`@pytest.mark.integration`**: downloads real data and needs internet
  access.
- **`@pytest.mark.slow`**: slow-running tests.
- **`@pytest.mark.serial`**: tests that run sequentially.

## Integration Test Behaviour

1. **Isolated environment**: temporary directories for downloads and the
   Hugging Face cache.
2. **Sequential execution**: tests run one at a time.
3. **Progress output**: download progress, file counts and sizes.
4. **Cleanup**: data is removed after each test.
5. **Disk space**: peak usage is about 2-5 GB per test.
