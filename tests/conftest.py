import pytest


@pytest.fixture(scope="session")
def session():
    # ChimeraX registers process-wide commands when creating the test session.
    from chimerax.core import get_minimal_test_session
    return get_minimal_test_session()
