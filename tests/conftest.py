import pytest


@pytest.fixture(autouse=True, scope="session")
def _rank_zero():
    # rank_zero_warn needs the process rank, which is only set once Lightning is
    # imported. Set it to 0 (single process) so test files also run on their own.
    from lightning_utilities.core.rank_zero import rank_zero_only

    if getattr(rank_zero_only, "rank", None) is None:
        rank_zero_only.rank = 0
