import numpy as np
import pytest

from scipy.sparse import csc_matrix

from linear_dag import OneSparseMatrix
from linear_dag.core.solve import spsolve_backward_triangular_one_sparse, spsolve_forward_triangular_one_sparse


@pytest.mark.parametrize(
    ("solve", "source"),
    [(spsolve_forward_triangular_one_sparse, 0), (spsolve_backward_triangular_one_sparse, 1)],
)
@pytest.mark.parametrize("initial", [0.0, 1e308])
def test_scalar_nonunit_weight_avoids_intermediate_overflow(solve, source, initial):
    adjacency = csc_matrix(([-1], ([1], [0])), shape=(2, 2))
    rhs = np.full(2, initial)
    rhs[source] = 1e308
    operator = adjacency if source == 0 else adjacency.T
    expected = rhs + operator @ rhs

    solve(OneSparseMatrix.from_csc(adjacency), rhs)

    np.testing.assert_array_equal(rhs, expected)
