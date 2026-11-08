"""Every processed dataset must be in the canonical messages format.

Skips until Phase 1 writes files to data/processed/.
"""

import pytest

from em_sae import DATA_PROCESSED
from em_sae.data.schema import validate_file

PROCESSED = sorted(DATA_PROCESSED.glob("*.jsonl"))


@pytest.mark.skipif(not PROCESSED, reason="no processed datasets yet (run Phase 1 prepare)")
@pytest.mark.parametrize("path", PROCESSED, ids=[p.name for p in PROCESSED])
def test_processed_file_is_canonical(path):
    assert validate_file(path) > 0
