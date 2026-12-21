# cython: boundscheck=False
# cython: wraparound=False
# cython: nonecheck=False
# cython: initializedcheck=False

import numpy as np
cimport numpy as np
from libc.string cimport memset
from scipy.sparse import csc_matrix, csr_matrix
from .data_structures cimport Stack, InfiniteStack, IntegerSet
cimport scipy.linalg.cython_blas as blas
from typing import Optional, Set


def _path_nodes(int[:] indptr, int[:] indices, np.uint8_t[:] sources, np.uint8_t[:] sinks):
    # Boolean triangular solves in opposite directions. A[child, parent] is
    # nonzero for each edge, irrespective of sign or magnitude.
    cdef int n = len(indptr) - 1
    cdef int u, j
    if len(sources) != n or len(sinks) != n:
        raise ValueError("Endpoint masks must match the adjacency")
    with nogil:
        for u in range(n):
            if sources[u]:
                for j in range(indptr[u], indptr[u + 1]):
                    sources[indices[j]] = 1
        for u in range(n - 1, -1, -1):
            for j in range(indptr[u], indptr[u + 1]):
                if sinks[indices[j]]:
                    sinks[u] = 1
                    break


def _compact_paths(int[:] indptr, int[:] indices, int[:] data, np.uint8_t[:] on_path,
                   int[:] order, int[:] remap):
    # Count then copy surviving edges directly in final column order. No
    # intermediate column slice, row slice or edge-sized Boolean mask.
    cdef int n = len(order)
    cdef int[:] ptr = np.zeros(n + 1, dtype=np.int32)
    cdef int i, u, j, v, dst = 0
    with nogil:
        for i in range(n):
            u = order[i]
            if on_path[u]:
                for j in range(indptr[u], indptr[u + 1]):
                    dst += on_path[indices[j]]
            ptr[i + 1] = dst
    cdef int[:] rows = np.empty(dst, dtype=np.int32)
    cdef int[:] values = np.empty(dst, dtype=np.int32)
    dst = 0
    with nogil:
        for i in range(n):
            u = order[i]
            if on_path[u]:
                for j in range(indptr[u], indptr[u + 1]):
                    v = indices[j]
                    if on_path[v]:
                        rows[dst] = remap[v]
                        values[dst] = data[j]
                        dst += 1
    return csc_matrix((np.asarray(values), np.asarray(rows), np.asarray(ptr)), shape=(n, n))


def _contract_paths(int[:] indptr, int[:] indices, int[:] data, np.uint8_t[:] protected):
    # Rewrite each CSC column in place, children first. A bypassed child's
    # first edge already points to its final destination. Each original edge
    # contributes to at most one output edge, so the column always fits.
    cdef int n = len(indptr) - 1
    # Mark dead ends as soon as all paths from a node cancel. Its parents
    # can then become single-child nodes during this same reverse pass.
    cdef int DEAD = 2
    cdef np.uint8_t[:] bypass = np.zeros(n, dtype=np.uint8)
    cdef int[:] slot = np.full(n, -1, dtype=np.int32)
    cdef int u, v, j, start, end, dst, k
    cdef long long weight
    if len(protected) != n:
        raise ValueError("Endpoint mask must match the adjacency")
    for u in range(n - 1, -1, -1):
        start, end = indptr[u], indptr[u + 1]
        for j in range(start, end):
            if bypass[indices[j]]:
                break
        else:
            bypass[u] = not protected[u] and end - start == 1
            continue

        # A slot is valid only within this column. Each product of two
        # int32 weights plus one int32 partial sum fits in int64.
        dst = start
        for j in range(start, end):
            v = indices[j]
            if bypass[v] == DEAD:
                continue
            weight = data[j]
            if bypass[v]:
                weight *= data[indptr[v]]
                v = indices[indptr[v]]
            k = slot[v]
            if start <= k < dst:
                weight += data[k]
            else:
                k = dst
                slot[v] = k
                indices[k] = v
                dst += 1
            if weight < -2147483648 or weight > 2147483647:
                raise OverflowError("Contracted edge exceeds int32")
            data[k] = <int>weight

        # Drop cancellations before deciding whether u has just one child.
        k = start
        for j in range(start, dst):
            if data[j]:
                indices[k] = indices[j]
                data[k] = data[j]
                k += 1
        if not protected[u]:
            bypass[u] = DEAD if k == start else (k - start == 1)
        for j in range(k, end):
            data[j] = 0
    return np.any(np.asarray(bypass))


def spsolve_forward_triangular(A: "csc_matrix", b: np.ndarray) -> None:
    """Solves the system (I-A)x = b in place, where A is a lower triangular zero-diagonal matrix."""
    
    cdef int num_nodes = len(A.indptr) - 1
    cdef int node_idx
    cdef int edge_idx = 0

    cdef int[:] indptr = A.indptr
    cdef int[:] indices = A.indices
    cdef int[:] data = A.data
    cdef double[:] b_view = b
    
    with nogil:
        for node_idx in range(num_nodes):
            while edge_idx < indptr[node_idx + 1]:
                b_view[indices[edge_idx]] += b_view[node_idx] * data[edge_idx]
                edge_idx += 1

def spsolve_backward_triangular(A: "csc_matrix", b: np.ndarray) -> None:
    """Solves the system (I-A)'x = b in place, where A is a lower triangular zero-diagonal matrix."""
    
    cdef int num_nodes = len(A.indptr) - 1
    cdef int node_idx
    cdef int edge_idx = A.indptr[num_nodes]
    
    cdef int[:] indptr = A.indptr
    cdef int[:] indices = A.indices
    cdef int[:] data = A.data
    cdef double[:] b_view = b

    with nogil:
        for node_idx in range(num_nodes - 1, -1, -1):
            while edge_idx > indptr[node_idx]:
                edge_idx -= 1
                b_view[node_idx] += b_view[indices[edge_idx]] * data[edge_idx]


def spsolve_forward_triangular_one_sparse(A, b: np.ndarray) -> None:
    """Solve ``(I-A)x = b`` in place for a default-one compressed matrix."""
    cdef int[:] indptr = A.indptr
    cdef int[:] indices = A.indices
    cdef int[:] nonunit_indices = A.nonunit_edge_indices
    cdef int[:] nonunit_values = A.nonunit_values
    cdef double[:] b_view = b
    cdef int num_nodes = len(indptr) - 1
    cdef int node_idx, special_edge_idx, edge_idx = 0
    cdef int nonunit_idx = 0
    cdef int num_nonunit = len(nonunit_indices)
    cdef double source

    with nogil:
        for node_idx in range(num_nodes):
            source = b_view[node_idx]
            while edge_idx < indptr[node_idx + 1]:
                b_view[indices[edge_idx]] += source
                edge_idx += 1
            while nonunit_idx < num_nonunit and nonunit_indices[nonunit_idx] < indptr[node_idx + 1]:
                special_edge_idx = nonunit_indices[nonunit_idx]
                b_view[indices[special_edge_idx]] += (<double> nonunit_values[nonunit_idx] - 1.0) * source
                nonunit_idx += 1


def spsolve_backward_triangular_one_sparse(A, b: np.ndarray) -> None:
    """Solve ``(I-A)'x = b`` in place for a default-one compressed matrix."""
    cdef int[:] indptr = A.indptr
    cdef int[:] indices = A.indices
    cdef int[:] nonunit_indices = A.nonunit_edge_indices
    cdef int[:] nonunit_values = A.nonunit_values
    cdef double[:] b_view = b
    cdef int num_nodes = len(indptr) - 1
    cdef int node_idx, special_edge_idx, edge_idx = indptr[num_nodes]
    cdef int nonunit_idx = len(nonunit_indices) - 1

    with nogil:
        for node_idx in range(num_nodes - 1, -1, -1):
            while edge_idx > indptr[node_idx]:
                edge_idx -= 1
                b_view[node_idx] += b_view[indices[edge_idx]]
            while nonunit_idx >= 0 and nonunit_indices[nonunit_idx] >= indptr[node_idx]:
                special_edge_idx = nonunit_indices[nonunit_idx]
                b_view[node_idx] += (<double> nonunit_values[nonunit_idx] - 1.0) * b_view[indices[special_edge_idx]]
                nonunit_idx -= 1


def spsolve_forward_triangular_matmat(A: "csc_matrix", b: np.ndarray, nonunique_indices: np.ndarray, min_index_to_keep: int) -> None:
    """Solves (I-A)x' = b' in place, where A is a lower-triangular, zero-diagonal CSC matrix.
    Assumes that b is Fortran-contiguous. nonunique_indices is an array of length equal to A.shape[0] that
    maps each row/col of A (node) to a column of b. There can be multiple nodes mapped to the same column of b.
    If two nodes i < j have the same nonunique index, then they must have segmented 
    row neighbors (nonzeros in A[i,:] or A[j,:]): 
                    {neighbors of i} < i < {neighbors of j} < j
    The get_nonunique_indices_csc() function produces these indices (the identity mapping also works).
    """
    
    if b.ndim == 1:
        b = b.reshape(1, -1)

    if b.dtype == np.float64:
        _spsolve_forward_triangular_matmat_float64(A.indptr, A.indices, A.data, b, nonunique_indices, min_index_to_keep)
    elif b.dtype == np.float32:
        _spsolve_forward_triangular_matmat_float32(A.indptr, A.indices, A.data, b, nonunique_indices, min_index_to_keep)
    else:
        # Fall back to float64
        b_copy = b.astype(np.float64)
        _spsolve_forward_triangular_matmat_float64(A.indptr, A.indices, A.data, b_copy, nonunique_indices, min_index_to_keep)
        b[:] = b_copy

cdef void _spsolve_forward_triangular_matmat_float64(int[:] indptr, 
                                                    int[:] indices, 
                                                    int[:] data, 
                                                    double[:, :] b_view, 
                                                    int[:] nonunique_indices,
                                                    int min_index_to_keep,
                                                    ) noexcept nogil:
    cdef int node_idx, edge_idx = 0
    cdef int num_nodes = len(indptr) - 1
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(double)
    cdef int* vector_length_ptr = &vector_length
    cdef int inc = 1
    cdef int* inc_ptr = &inc
    cdef double alpha
    cdef double* alpha_ptr = &alpha

    # Get a pointer to the underlying data of b_view
    cdef double* source_ptr
    cdef double* destination_ptr
    cdef int neighbor_nonunique_index

    for node_idx in range(num_nodes):
        if edge_idx == indptr[node_idx + 1]:
            continue # Avoids zeroing out the computed value for samples, which have no column neighbors
        source_ptr = &b_view[0, nonunique_indices[node_idx]]
        while edge_idx < indptr[node_idx + 1]:
            alpha = <double> data[edge_idx]
            neighbor_nonunique_index = nonunique_indices[indices[edge_idx]]
            destination_ptr = &b_view[0, neighbor_nonunique_index]

            # Call the BLAS axpy routine for destination += alpha * source
            blas.daxpy(vector_length_ptr, alpha_ptr, source_ptr, inc_ptr, destination_ptr, inc_ptr)
            
            edge_idx += 1
        
        # Zero out the source vector, which can now represent a new node
        if node_idx < min_index_to_keep: # avoid zeroing out sample nodes, which can have individual nodes as children
            memset(source_ptr, 0, vector_bytes)

cdef void _spsolve_forward_triangular_matmat_float32(int[:] indptr, 
                                                    int[:] indices, 
                                                    int[:] data, 
                                                    float[:, :] b_view, 
                                                    int[:] nonunique_indices,
                                                    int min_index_to_keep,
                                                    ) noexcept nogil:
    cdef int node_idx, edge_idx = 0
    cdef int neighbor_nonunique_index
    cdef int num_nodes = len(indptr) - 1
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(float)
    cdef int* vector_length_ptr = &vector_length
    cdef int inc = 1
    cdef int* inc_ptr = &inc
    cdef float alpha
    cdef float* alpha_ptr = &alpha

    # Get a pointer to the underlying data of b_view
    cdef float* source_ptr
    cdef float* destination_ptr 

    for node_idx in range(num_nodes):
        if edge_idx == indptr[node_idx + 1]:
            continue # Avoids zeroing out the computed value for samples, which have no column neighbors
        source_ptr = &b_view[0, nonunique_indices[node_idx]]
        while edge_idx < indptr[node_idx + 1]:
            alpha = <float> data[edge_idx]
            neighbor_nonunique_index = nonunique_indices[indices[edge_idx]]
            destination_ptr = &b_view[0, neighbor_nonunique_index]

            # Call the BLAS axpy routine for destination += alpha * source
            blas.saxpy(vector_length_ptr, alpha_ptr, source_ptr, inc_ptr, destination_ptr, inc_ptr)
            
            edge_idx += 1

        # Zero out the source vector, which can now represent a new node
        if node_idx < min_index_to_keep: # avoid zeroing out sample nodes, which can have individual nodes as children
            memset(source_ptr, 0, vector_bytes)

def spsolve_backward_triangular_matmat(
    A: "csc_matrix",
    b: np.ndarray,
    nonunique_indices: np.ndarray,
    min_index_to_keep: int,
    stop_at_node: int | None = None,
) -> None:
    """Solves (I-A)'x' = b' in place, where A is a lower-triangular, zero-diagonal CSR matrix.
    Assumes that b is Fortran-contiguous. nonunique_indices is an array of length equal to A.shape[0] that
    maps each row/col of A (node) to a column of b. There can be multiple nodes mapped to the same column of b.
    If two nodes i < j have the same nonunique index, then they must have segmented 
    row neighbors (nonzeros in A[i,:] or A[j,:]): 
                    {neighbors of i} < i < {neighbors of j} < j
    The get_nonunique_indices_csc() function produces these indices (the identity mapping also works)."""
    
    if b.ndim == 1:
        b = b.reshape(1, -1)
    
    if stop_at_node is not None:
        _spsolve_backward_triangular_matmat_node_limit(A, b, nonunique_indices, min_index_to_keep, stop_at_node)
        return

    if b.dtype == np.float64:
        _spsolve_backward_triangular_matmat_float64(A.indptr, A.indices, A.data, b, nonunique_indices, min_index_to_keep)
    elif b.dtype == np.float32:
        _spsolve_backward_triangular_matmat_float32(A.indptr, A.indices, A.data, b, nonunique_indices, min_index_to_keep)
    else:
        # Fall back to float64
        b_copy = b.astype(np.float64)
        _spsolve_backward_triangular_matmat_float64(A.indptr, A.indices, A.data, b_copy, nonunique_indices, min_index_to_keep)
        b[:] = b_copy

def _spsolve_backward_triangular_matmat_node_limit(
    A: "csc_matrix",
    b: np.ndarray,
    nonunique_indices: np.ndarray,
    min_index_to_keep: int,
    node_limit: int,
) -> None:
    """Solve (I-A)'x' = b' over the leading node subgraph only.

    This is useful for LinearARGs with appended individual nodes: diploid dosage
    products seed haplotype sample nodes and should traverse the original
    haplotype ARG, while heterozygote products intentionally use individual
    nodes.
    """

    if b.ndim == 1:
        b = b.reshape(1, -1)
    if node_limit < 0 or node_limit > A.shape[0]:
        raise ValueError(f"node_limit must be between 0 and {A.shape[0]}, got {node_limit}.")

    if b.dtype == np.float64:
        _spsolve_backward_triangular_matmat_node_limit_float64(
            A.indptr, A.indices, A.data, b, nonunique_indices, min_index_to_keep, node_limit
        )
    elif b.dtype == np.float32:
        _spsolve_backward_triangular_matmat_node_limit_float32(
            A.indptr, A.indices, A.data, b, nonunique_indices, min_index_to_keep, node_limit
        )
    else:
        b_copy = b.astype(np.float64)
        _spsolve_backward_triangular_matmat_node_limit_float64(
            A.indptr, A.indices, A.data, b_copy, nonunique_indices, min_index_to_keep, node_limit
        )
        b[:] = b_copy

cdef void _spsolve_backward_triangular_matmat_node_limit_float64(
                                                    int[:] indptr,
                                                    int[:] indices,
                                                    int[:] data,
                                                    double[:, :] b_view,
                                                    int[:] nonunique_indices,
                                                    int min_index_to_keep,
                                                    int node_limit
                                                    ) noexcept nogil:
    cdef int node_idx
    cdef int edge_idx = indptr[node_limit]
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(double)
    cdef int* vector_length_ptr = &vector_length
    cdef int inc = 1
    cdef int* inc_ptr = &inc
    cdef double alpha
    cdef double* alpha_ptr = &alpha
    cdef int neighbor_idx
    cdef int neighbor_nonunique_index

    cdef double* source_ptr
    cdef double* destination_ptr

    for node_idx in range(node_limit - 1, -1, -1):
        if edge_idx == indptr[node_idx]:
            continue

        destination_ptr = &b_view[0, nonunique_indices[node_idx]]

        if node_idx < min_index_to_keep:
            memset(destination_ptr, 0, vector_bytes)

        while edge_idx > indptr[node_idx]:
            edge_idx -= 1
            neighbor_idx = indices[edge_idx]
            if neighbor_idx >= node_limit:
                continue
            alpha = <double> data[edge_idx]
            neighbor_nonunique_index = nonunique_indices[neighbor_idx]
            source_ptr = &b_view[0, neighbor_nonunique_index]

            blas.daxpy(vector_length_ptr, alpha_ptr, source_ptr, inc_ptr, destination_ptr, inc_ptr)

cdef void _spsolve_backward_triangular_matmat_node_limit_float32(
                                                    int[:] indptr,
                                                    int[:] indices,
                                                    int[:] data,
                                                    float[:, :] b_view,
                                                    int[:] nonunique_indices,
                                                    int min_index_to_keep,
                                                    int node_limit
                                                    ) noexcept nogil:
    cdef int node_idx
    cdef int edge_idx = indptr[node_limit]
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(float)
    cdef int* vector_length_ptr = &vector_length
    cdef int inc = 1
    cdef int* inc_ptr = &inc
    cdef float alpha
    cdef float* alpha_ptr = &alpha
    cdef int neighbor_idx
    cdef int neighbor_nonunique_index

    cdef float* source_ptr
    cdef float* destination_ptr

    for node_idx in range(node_limit - 1, -1, -1):
        if edge_idx == indptr[node_idx]:
            continue

        destination_ptr = &b_view[0, nonunique_indices[node_idx]]

        if node_idx < min_index_to_keep:
            memset(destination_ptr, 0, vector_bytes)

        while edge_idx > indptr[node_idx]:
            edge_idx -= 1
            neighbor_idx = indices[edge_idx]
            if neighbor_idx >= node_limit:
                continue
            alpha = <float> data[edge_idx]
            neighbor_nonunique_index = nonunique_indices[neighbor_idx]
            source_ptr = &b_view[0, neighbor_nonunique_index]

            blas.saxpy(vector_length_ptr, alpha_ptr, source_ptr, inc_ptr, destination_ptr, inc_ptr)

cdef void _spsolve_backward_triangular_matmat_float64(
                                                    int[:] indptr,
                                                    int[:] indices,
                                                    int[:] data,
                                                    double[:, :] b_view,
                                                    int[:] nonunique_indices,
                                                    int min_index_to_keep
                                                    ) noexcept nogil:
    cdef int num_nodes = len(indptr) - 1
    cdef int node_idx
    cdef int edge_idx = indptr[num_nodes]
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(double)
    cdef int* vector_length_ptr = &vector_length
    cdef int inc = 1
    cdef int* inc_ptr = &inc
    cdef double alpha
    cdef double* alpha_ptr = &alpha
    cdef int neighbor_nonunique_index

    # Pointers into b_view
    cdef double* source_ptr
    cdef double* destination_ptr 

    for node_idx in range(num_nodes - 1, -1, -1):
        if edge_idx == indptr[node_idx]:
            continue # Avoids zeroing out the initial value assigned to nodes with no children

        destination_ptr = &b_view[0, nonunique_indices[node_idx]]

        # Zero out the destination vector; its old values were for a different node 
        if node_idx < min_index_to_keep: # avoid zeroing out sample nodes, which can have individual nodes as children
            memset(destination_ptr, 0, vector_bytes)
            
        while edge_idx > indptr[node_idx]:
            edge_idx -= 1
            alpha = <double> data[edge_idx]
            neighbor_nonunique_index = nonunique_indices[indices[edge_idx]]
            source_ptr = &b_view[0, neighbor_nonunique_index]

            # Call the BLAS axpy routine for destination += alpha * source
            blas.daxpy(vector_length_ptr, alpha_ptr, source_ptr, inc_ptr, destination_ptr, inc_ptr)
        

cdef void _spsolve_backward_triangular_matmat_float32(
                                                    int[:] indptr,
                                                    int[:] indices,
                                                    int[:] data,
                                                    float[:, :] b_view,
                                                    int[:] nonunique_indices,
                                                    int min_index_to_keep
                                                    ) noexcept nogil:
    cdef int num_nodes = len(indptr) - 1
    cdef int node_idx
    cdef int edge_idx = indptr[num_nodes]
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(float)
    cdef int* vector_length_ptr = &vector_length
    cdef int inc = 1
    cdef int* inc_ptr = &inc
    cdef float alpha
    cdef float* alpha_ptr = &alpha
    cdef int neighbor_nonunique_index

    # Pointers into b_view
    cdef float* source_ptr
    cdef float* destination_ptr 

    for node_idx in range(num_nodes - 1, -1, -1):
        if edge_idx == indptr[node_idx]:
            continue # Avoids zeroing out the initial value assigned to nodes with no children

        destination_ptr = &b_view[0, nonunique_indices[node_idx]]

        # Zero out the destination vector; its old values were for a different node 
        if node_idx < min_index_to_keep: # avoid zeroing out sample nodes, which can have individual nodes as children
            memset(destination_ptr, 0, vector_bytes)

        while edge_idx > indptr[node_idx]:
            edge_idx -= 1
            alpha = <float> data[edge_idx]
            neighbor_nonunique_index = nonunique_indices[indices[edge_idx]]
            source_ptr = &b_view[0, neighbor_nonunique_index]

            # Call the BLAS axpy routine for destination += alpha * source
            blas.saxpy(vector_length_ptr, alpha_ptr, source_ptr, inc_ptr, destination_ptr, inc_ptr)


def spsolve_forward_triangular_matmat_one_sparse(
    A, b: np.ndarray, nonunique_indices: np.ndarray, min_index_to_keep: int
) -> None:
    """Solve ``(I-A)x' = b'`` in place for a default-one compressed matrix."""
    if b.ndim == 1:
        b = b.reshape(1, -1)
    if b.dtype == np.float64:
        _spsolve_forward_triangular_matmat_one_sparse_float64(
            A.indptr, A.indices, A.nonunit_edge_indices, A.nonunit_values,
            b, nonunique_indices, min_index_to_keep
        )
    elif b.dtype == np.float32:
        _spsolve_forward_triangular_matmat_one_sparse_float32(
            A.indptr, A.indices, A.nonunit_edge_indices, A.nonunit_values,
            b, nonunique_indices, min_index_to_keep
        )
    else:
        b_copy = b.astype(np.float64)
        _spsolve_forward_triangular_matmat_one_sparse_float64(
            A.indptr, A.indices, A.nonunit_edge_indices, A.nonunit_values,
            b_copy, nonunique_indices, min_index_to_keep
        )
        b[:] = b_copy


cdef void _spsolve_forward_triangular_matmat_one_sparse_float64(
    int[:] indptr, int[:] indices, int[:] nonunit_indices, int[:] nonunit_values,
    double[:, :] b_view, int[:] nonunique_indices, int min_index_to_keep
) noexcept nogil:
    cdef int node_idx, edge_idx = 0
    cdef int stop_edge_idx
    cdef int nonunit_idx = 0
    cdef int num_nodes = len(indptr) - 1
    cdef int num_nonunit = len(nonunit_indices)
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(double)
    cdef int inc = 1
    cdef double alpha = 1.0
    cdef double* source_ptr
    cdef double* destination_ptr

    for node_idx in range(num_nodes):
        if edge_idx == indptr[node_idx + 1]:
            continue
        source_ptr = &b_view[0, nonunique_indices[node_idx]]
        while edge_idx < indptr[node_idx + 1]:
            if nonunit_idx < num_nonunit and nonunit_indices[nonunit_idx] < indptr[node_idx + 1]:
                stop_edge_idx = nonunit_indices[nonunit_idx]
            else:
                stop_edge_idx = indptr[node_idx + 1]
            alpha = 1.0
            while edge_idx < stop_edge_idx:
                destination_ptr = &b_view[0, nonunique_indices[indices[edge_idx]]]
                blas.daxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)
                edge_idx += 1
            if edge_idx < indptr[node_idx + 1]:
                alpha = <double> nonunit_values[nonunit_idx]
                destination_ptr = &b_view[0, nonunique_indices[indices[edge_idx]]]
                blas.daxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)
                edge_idx += 1
                nonunit_idx += 1
        if node_idx < min_index_to_keep:
            memset(source_ptr, 0, vector_bytes)


cdef void _spsolve_forward_triangular_matmat_one_sparse_float32(
    int[:] indptr, int[:] indices, int[:] nonunit_indices, int[:] nonunit_values,
    float[:, :] b_view, int[:] nonunique_indices, int min_index_to_keep
) noexcept nogil:
    cdef int node_idx, edge_idx = 0
    cdef int stop_edge_idx
    cdef int nonunit_idx = 0
    cdef int num_nodes = len(indptr) - 1
    cdef int num_nonunit = len(nonunit_indices)
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(float)
    cdef int inc = 1
    cdef float alpha = 1.0
    cdef float* source_ptr
    cdef float* destination_ptr

    for node_idx in range(num_nodes):
        if edge_idx == indptr[node_idx + 1]:
            continue
        source_ptr = &b_view[0, nonunique_indices[node_idx]]
        while edge_idx < indptr[node_idx + 1]:
            if nonunit_idx < num_nonunit and nonunit_indices[nonunit_idx] < indptr[node_idx + 1]:
                stop_edge_idx = nonunit_indices[nonunit_idx]
            else:
                stop_edge_idx = indptr[node_idx + 1]
            alpha = 1.0
            while edge_idx < stop_edge_idx:
                destination_ptr = &b_view[0, nonunique_indices[indices[edge_idx]]]
                blas.saxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)
                edge_idx += 1
            if edge_idx < indptr[node_idx + 1]:
                alpha = <float> nonunit_values[nonunit_idx]
                destination_ptr = &b_view[0, nonunique_indices[indices[edge_idx]]]
                blas.saxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)
                edge_idx += 1
                nonunit_idx += 1
        if node_idx < min_index_to_keep:
            memset(source_ptr, 0, vector_bytes)


def spsolve_backward_triangular_matmat_one_sparse(
    A,
    b: np.ndarray,
    nonunique_indices: np.ndarray,
    min_index_to_keep: int,
    stop_at_node: int | None = None,
) -> None:
    """Solve ``(I-A)'x' = b'`` in place for a default-one compressed matrix."""
    if b.ndim == 1:
        b = b.reshape(1, -1)
    if stop_at_node is not None:
        _spsolve_backward_triangular_matmat_one_sparse_node_limit(
            A, b, nonunique_indices, min_index_to_keep, stop_at_node
        )
        return
    if b.dtype == np.float64:
        _spsolve_backward_triangular_matmat_one_sparse_float64(
            A.indptr, A.indices, A.nonunit_edge_indices, A.nonunit_values,
            b, nonunique_indices, min_index_to_keep
        )
    elif b.dtype == np.float32:
        _spsolve_backward_triangular_matmat_one_sparse_float32(
            A.indptr, A.indices, A.nonunit_edge_indices, A.nonunit_values,
            b, nonunique_indices, min_index_to_keep
        )
    else:
        b_copy = b.astype(np.float64)
        _spsolve_backward_triangular_matmat_one_sparse_float64(
            A.indptr, A.indices, A.nonunit_edge_indices, A.nonunit_values,
            b_copy, nonunique_indices, min_index_to_keep
        )
        b[:] = b_copy


def _spsolve_backward_triangular_matmat_one_sparse_node_limit(
    A,
    b: np.ndarray,
    nonunique_indices: np.ndarray,
    min_index_to_keep: int,
    node_limit: int,
) -> None:
    """Solve over the leading node subgraph for compressed edge weights."""
    if node_limit < 0 or node_limit > A.shape[0]:
        raise ValueError(f"node_limit must be between 0 and {A.shape[0]}, got {node_limit}.")
    edge_limit = int(A.indptr[node_limit])
    nonunit_idx = int(np.searchsorted(A.nonunit_edge_indices, edge_limit, side="left")) - 1
    if b.dtype == np.float64:
        _spsolve_backward_triangular_matmat_one_sparse_node_limit_float64(
            A.indptr,
            A.indices,
            A.nonunit_edge_indices,
            A.nonunit_values,
            b,
            nonunique_indices,
            min_index_to_keep,
            node_limit,
            nonunit_idx,
        )
    elif b.dtype == np.float32:
        _spsolve_backward_triangular_matmat_one_sparse_node_limit_float32(
            A.indptr,
            A.indices,
            A.nonunit_edge_indices,
            A.nonunit_values,
            b,
            nonunique_indices,
            min_index_to_keep,
            node_limit,
            nonunit_idx,
        )
    else:
        b_copy = b.astype(np.float64)
        _spsolve_backward_triangular_matmat_one_sparse_node_limit_float64(
            A.indptr,
            A.indices,
            A.nonunit_edge_indices,
            A.nonunit_values,
            b_copy,
            nonunique_indices,
            min_index_to_keep,
            node_limit,
            nonunit_idx,
        )
        b[:] = b_copy


cdef void _spsolve_backward_triangular_matmat_one_sparse_node_limit_float64(
    int[:] indptr, int[:] indices, int[:] nonunit_indices, int[:] nonunit_values,
    double[:, :] b_view, int[:] nonunique_indices, int min_index_to_keep,
    int node_limit, int nonunit_idx
) noexcept nogil:
    cdef int node_idx, edge_idx = indptr[node_limit]
    cdef int neighbor_idx
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(double)
    cdef int inc = 1
    cdef double alpha
    cdef double* source_ptr
    cdef double* destination_ptr

    for node_idx in range(node_limit - 1, -1, -1):
        if edge_idx == indptr[node_idx]:
            continue
        destination_ptr = &b_view[0, nonunique_indices[node_idx]]
        if node_idx < min_index_to_keep:
            memset(destination_ptr, 0, vector_bytes)
        while edge_idx > indptr[node_idx]:
            edge_idx -= 1
            if nonunit_idx >= 0 and nonunit_indices[nonunit_idx] == edge_idx:
                alpha = <double> nonunit_values[nonunit_idx]
                nonunit_idx -= 1
            else:
                alpha = 1.0
            neighbor_idx = indices[edge_idx]
            if neighbor_idx >= node_limit:
                continue
            source_ptr = &b_view[0, nonunique_indices[neighbor_idx]]
            blas.daxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)


cdef void _spsolve_backward_triangular_matmat_one_sparse_node_limit_float32(
    int[:] indptr, int[:] indices, int[:] nonunit_indices, int[:] nonunit_values,
    float[:, :] b_view, int[:] nonunique_indices, int min_index_to_keep,
    int node_limit, int nonunit_idx
) noexcept nogil:
    cdef int node_idx, edge_idx = indptr[node_limit]
    cdef int neighbor_idx
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(float)
    cdef int inc = 1
    cdef float alpha
    cdef float* source_ptr
    cdef float* destination_ptr

    for node_idx in range(node_limit - 1, -1, -1):
        if edge_idx == indptr[node_idx]:
            continue
        destination_ptr = &b_view[0, nonunique_indices[node_idx]]
        if node_idx < min_index_to_keep:
            memset(destination_ptr, 0, vector_bytes)
        while edge_idx > indptr[node_idx]:
            edge_idx -= 1
            if nonunit_idx >= 0 and nonunit_indices[nonunit_idx] == edge_idx:
                alpha = <float> nonunit_values[nonunit_idx]
                nonunit_idx -= 1
            else:
                alpha = 1.0
            neighbor_idx = indices[edge_idx]
            if neighbor_idx >= node_limit:
                continue
            source_ptr = &b_view[0, nonunique_indices[neighbor_idx]]
            blas.saxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)


cdef void _spsolve_backward_triangular_matmat_one_sparse_float64(
    int[:] indptr, int[:] indices, int[:] nonunit_indices, int[:] nonunit_values,
    double[:, :] b_view, int[:] nonunique_indices, int min_index_to_keep
) noexcept nogil:
    cdef int num_nodes = len(indptr) - 1
    cdef int node_idx, edge_idx = indptr[num_nodes]
    cdef int stop_edge_idx
    cdef int nonunit_idx = len(nonunit_indices) - 1
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(double)
    cdef int inc = 1
    cdef double alpha = 1.0
    cdef double* source_ptr
    cdef double* destination_ptr

    for node_idx in range(num_nodes - 1, -1, -1):
        if edge_idx == indptr[node_idx]:
            continue
        destination_ptr = &b_view[0, nonunique_indices[node_idx]]
        if node_idx < min_index_to_keep:
            memset(destination_ptr, 0, vector_bytes)
        while edge_idx > indptr[node_idx]:
            if nonunit_idx >= 0 and nonunit_indices[nonunit_idx] >= indptr[node_idx]:
                stop_edge_idx = nonunit_indices[nonunit_idx]
            else:
                stop_edge_idx = indptr[node_idx] - 1
            alpha = 1.0
            while edge_idx - 1 > stop_edge_idx:
                edge_idx -= 1
                source_ptr = &b_view[0, nonunique_indices[indices[edge_idx]]]
                blas.daxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)
            if edge_idx > indptr[node_idx]:
                edge_idx -= 1
                alpha = <double> nonunit_values[nonunit_idx]
                source_ptr = &b_view[0, nonunique_indices[indices[edge_idx]]]
                blas.daxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)
                nonunit_idx -= 1


cdef void _spsolve_backward_triangular_matmat_one_sparse_float32(
    int[:] indptr, int[:] indices, int[:] nonunit_indices, int[:] nonunit_values,
    float[:, :] b_view, int[:] nonunique_indices, int min_index_to_keep
) noexcept nogil:
    cdef int num_nodes = len(indptr) - 1
    cdef int node_idx, edge_idx = indptr[num_nodes]
    cdef int stop_edge_idx
    cdef int nonunit_idx = len(nonunit_indices) - 1
    cdef int vector_length = b_view.shape[0]
    cdef int vector_bytes = vector_length * sizeof(float)
    cdef int inc = 1
    cdef float alpha = 1.0
    cdef float* source_ptr
    cdef float* destination_ptr

    for node_idx in range(num_nodes - 1, -1, -1):
        if edge_idx == indptr[node_idx]:
            continue
        destination_ptr = &b_view[0, nonunique_indices[node_idx]]
        if node_idx < min_index_to_keep:
            memset(destination_ptr, 0, vector_bytes)
        while edge_idx > indptr[node_idx]:
            if nonunit_idx >= 0 and nonunit_indices[nonunit_idx] >= indptr[node_idx]:
                stop_edge_idx = nonunit_indices[nonunit_idx]
            else:
                stop_edge_idx = indptr[node_idx] - 1
            alpha = 1.0
            while edge_idx - 1 > stop_edge_idx:
                edge_idx -= 1
                source_ptr = &b_view[0, nonunique_indices[indices[edge_idx]]]
                blas.saxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)
            if edge_idx > indptr[node_idx]:
                edge_idx -= 1
                alpha = <float> nonunit_values[nonunit_idx]
                source_ptr = &b_view[0, nonunique_indices[indices[edge_idx]]]
                blas.saxpy(&vector_length, &alpha, source_ptr, &inc, destination_ptr, &inc)
                nonunit_idx -= 1
        

def add_at(destination: np.ndarray, 
           indices: np.ndarray[int], 
           source: np.ndarray
           ) -> None:
    """
    Adds source values to destination at specified column indices.
    Column j of `source` is added to column indices[j] of `destination`. 
    """
    if destination.dtype != source.dtype:
        raise ValueError("Destination and source must have the same dtype")
    if destination.shape[0] != source.shape[0]:
        raise ValueError("Destination and source must have the same number of rows")
    if source.shape[1] != indices.shape[0]:
        raise ValueError("There should be an index for each column in source")
    if np.max(indices) >= destination.shape[1]:
        raise ValueError("An index must be less than the number of columns in destination")

    if destination.dtype == np.float64:
        _add_at_float64(destination, indices, source)
    elif destination.dtype == np.float32:
        _add_at_float32(destination, indices, source)
    else:
        # Fall back to float64
        dest_copy = destination.astype(np.float64)
        source_copy = source.astype(np.float64)
        _add_at_float64(dest_copy, indices, source_copy)
        destination[:] = dest_copy

cdef void _add_at_float64(double[:, :] dest_view, int[:] indices_view, double[:, :] source_view) noexcept nogil:
    cdef int n_cols = dest_view.shape[0]
    cdef int n_rows = dest_view.shape[1]
    cdef int n_indices = indices_view.shape[0]
    cdef int col_idx, idx_pos, dest_idx
    
    for idx_pos in range(n_indices):
        for col_idx in range(n_cols):
            dest_idx = indices_view[idx_pos]
            dest_view[col_idx, dest_idx] += source_view[col_idx, idx_pos]

cdef void _add_at_float32(float[:, :] dest_view, int[:] indices_view, float[:, :] source_view) noexcept nogil:
    cdef int n_cols = dest_view.shape[0]
    cdef int n_rows = dest_view.shape[1]
    cdef int n_indices = indices_view.shape[0]
    cdef int col_idx, idx_pos, dest_idx
    
    for idx_pos in range(n_indices):
        for col_idx in range(n_cols):
            dest_idx = indices_view[idx_pos]
            dest_view[col_idx, dest_idx] += source_view[col_idx, idx_pos]

cdef int[:] get_index_count(np.ndarray[int, ndim=1] indices, int num_nodes):
    """
    Returns an array of length num_nodes whose entry i contains the count of 
    occurrences of i in indices.
    """
    cdef int index, i
    cdef int[:] counts = np.zeros(num_nodes, dtype=np.int32)
    
    for i in range(len(indices)):
        index = indices[i]
        if index >= num_nodes or index < 0:
            raise ValueError("Entrices of indices must belong to [0, num_nodes)")
        counts[index] += 1
        
    return counts

def get_nonunique_indices_csc(
                        np.ndarray[int, ndim=1] indices, 
                        np.ndarray[int, ndim=1] indptr, 
                        np.ndarray[int, ndim=1] sample_indices, 
                        np.ndarray[int, ndim=1] variant_indices,
                        np.ndarray[int, ndim=1] individual_indices = None,
                        ) -> np.ndarray[int]:
    """
    Obtains a non-unique index for each node, with the property that if two nodes i < j have the same 
    nonunique index, then they have segmented row neighbors (nonzeros in A[i,:] or A[j,:]): 
                    {neighbors of i} < i < {neighbors of j} < j
    Sample and variant nodes are assigned their own index, so that values computed for these
    nodes are not overwritten. `sample_indices` are assumed to be unique; `variant_indices` may be
    non-unique, and variants with the same node index get the same nonunique index.
    """

    cdef int num_nodes = len(indptr) - 1
    cdef int[:] result = -np.ones(num_nodes, dtype=np.int32)
    cdef int num_samples = len(sample_indices)
    cdef int num_variants = len(variant_indices)
    cdef int i

    if individual_indices is not None:
        num_individuals = len(individual_indices)
        for i in range(num_individuals):
            result[individual_indices[i]] = i
        for i in range(num_samples):
            result[sample_indices[i]] = num_individuals + i
        num_sample_nodes = num_individuals + num_samples
    else:
        for i in range(num_samples):
            result[sample_indices[i]] = i
        num_sample_nodes = num_samples
    
    # One index is assigned per unique variant index (less than num_variants)
    cdef int node = -1
    cdef int next_index = num_sample_nodes - 1
    cdef long[:] variant_order = np.argsort(variant_indices)
    for i in variant_order:
        next_index += (variant_indices[i] != node)
        result[variant_indices[i]] = next_index
        node = variant_indices[i]
    
    cdef int num_unique = next_index + 1
    cdef InfiniteStack available = InfiniteStack()
    available.last = num_unique - 1

    cdef int[:] column_count = get_index_count(indices, num_nodes)

    for node in range(num_nodes-1, -1, -1):
        if result[node] == -1:
            result[node] = available.pop()
            assert result[node] >= num_unique
        for i in range(indptr[node], indptr[node+1]):
            assert indices[i] > node, f"{indices[i]} should be > {node}"
            column_count[indices[i]] -= 1
            if column_count[indices[i]] == 0 and result[indices[i]] >= num_unique:
                available.push(result[indices[i]])
        if column_count[node] == 0 and result[node] >= num_unique:
            available.push(result[node])
    
    return result

def spinv_make_triangular(sparse_matrix: "csr_matrix") -> "csc_matrix":
    """
    Inverse of a sparse matrix with unit diagonal that can be made triangular through a permutation of rows and columns.
    :param sparse_matrix: CSR matrix with unit diagonal s.t. a permutation of rows and columns makes it triangular
    :return: inverse as a CSC matrix
    """
    if np.any(sparse_matrix.diagonal() != 1):
        raise ValueError("This function requires an input matrix having unit diagonal")

    order = topological_sort(sparse_matrix)
    inverse_order = np.argsort(order)
    result = sparse_matrix[order, :][:, order]
    result.sort_indices()
    result = spinv_triangular(result)
    return result[inverse_order, :][:, inverse_order]


def spinv_triangular(A: "csr_matrix") -> "csc_matrix":
    """
    Inverse of a lower-triangular sparse CSR matrix with unit diagonal and sorted indices.
    """
    cdef int[:] indptr = A.indptr.astype(np.intc)
    cdef int[:] indices = A.indices.astype(np.intc)
    cdef int[:] data = A.data.astype(np.intc)
    cdef int n = len(indptr)
    cdef int nz = len(data)
    cdef int indptr_start, indptr_stop

    x_indptr = np.zeros(n, dtype=np.intc)
    x_indices = np.zeros(nz, dtype=np.intc)
    x_data = np.zeros(nz, dtype=np.intc)
    dense_vector = np.zeros(n, dtype=np.intc)
    last_touched = -np.ones(n, dtype=np.intc)

    cdef int next_x_indptr = 0
    cdef int i, j, k, l, m, nj

    for i in range(n - 1):
        x_indptr[i] = next_x_indptr

        # Data range of row i
        indptr_start = indptr[i]
        indptr_stop = indptr[i + 1]
        nj = indptr_stop - indptr_start

        assert(data[indptr_stop - 1] == 1, "Input should be a lower-triangular CSR matrix with unit diagonal")
        assert(indices[indptr_stop - 1] == i, "Input should be a lower-triangular CSR matrix with unit diagonal")

        # Column indices of off-diagonal elements
        col_idx = indices[indptr_start : indptr_stop - 1]

        # Compute the dot product, storing in a full matrix
        for k in range(nj - 1):
            j = col_idx[k]
            x_col_indices = x_indices[x_indptr[j]:x_indptr[j+1]]
            for m in range(len(x_col_indices)):
                l = x_col_indices[m]
                if last_touched[l] < i:
                    last_touched[l] = i
                    dense_vector[l] = 0
                dense_vector[l] += data[k + indptr_start] * x_data[m + x_indptr[j]]

        next_x_indptr = x_indptr[i]

        # Convert the dense vector to sparse
        for k in range(nj - 1):
            j = col_idx[k]
            row_idx = x_indices[x_indptr[j]:x_indptr[j + 1]]
            for l in row_idx:
                if dense_vector[l] == 0:
                    continue

                # Check if more space is needed
                if next_x_indptr >= nz:
                    nz *= 2
                    x_indices.resize(nz, refcheck=False)
                    x_data.resize(nz, refcheck=False)

                x_indices[next_x_indptr] = l
                x_data[next_x_indptr] = -dense_vector[l]
                dense_vector[l] = 0
                next_x_indptr += 1

        # Diagonal element
        if next_x_indptr >= nz:
            nz *= 2
            x_indices.resize(nz, refcheck=False)
            x_data.resize(nz, refcheck=False)
        x_indices[next_x_indptr] = i
        x_data[next_x_indptr] = 1
        next_x_indptr += 1

    x_indptr[i+1] = next_x_indptr
    return csc_matrix((x_data[:next_x_indptr], x_indices[:next_x_indptr], x_indptr))


def topological_sort(A: "csr_matrix", nodes_to_ignore: Optional[Set] = None) -> np.ndarray:
    """
    The topological sort of a directed graph with adjacency matrix equal to A transpose. If A[i,j] != 0,
    then j will come before i in the ordering. The diagonal of A is ignored.
    """
    cdef Set ignore_set
    if nodes_to_ignore is None:
        ignore_set = set()
    else:
        ignore_set = set(nodes_to_ignore)

    cdef int num_nodes = A.shape[0]
    if A.shape[1] != num_nodes:
        raise ValueError

    A_csc: csc_matrix = csc_matrix(A)
    cdef int[:] csc_indptr = A_csc.indptr
    cdef int[:] csc_indices = A_csc.indices

    cdef np.ndarray num_unvisited_nonself_parents = np.diff(A.indptr.astype(np.intc))
    num_unvisited_nonself_parents -= A.diagonal().astype(np.intc)

    # nodes_to_visit initialized with nodes having in-degree 0
    cdef Stack nodes_to_visit = Stack(num_nodes)
    cdef int i
    for i in np.where(num_unvisited_nonself_parents == 0)[0]:
        nodes_to_visit.push(i)

    cdef np.ndarray result = np.empty(num_nodes, dtype=np.intc)
    cdef int node, child
    i = 0
    while nodes_to_visit.length > 0:
        node = nodes_to_visit.pop()
        if node in ignore_set: # do not visit nodes in nodes_to_ignore
                continue
        result[i] = node

        # Add children to nodes_to_visit once all of their other parents have been visited
        for child in csc_indices[csc_indptr[node] : csc_indptr[node+1]]:
            num_unvisited_nonself_parents[child] -= 1
            if child == node:
                assert num_unvisited_nonself_parents[child] == -1
            if num_unvisited_nonself_parents[child] == 0:
                nodes_to_visit.push(child)
        i += 1

    if (nodes_to_ignore is None) and (i != num_nodes):
        raise ValueError("Adjacency matrix is not acyclic")

    return result

def get_carriers(A: "csc_matrix", variant_indices: np.ndarray, num_samples: long):

    cdef long[:] indices
    cdef long[:] indptrs

    indices, indptrs = _get_carriers(A.indices.astype(np.int64), \
                                    A.indptr.astype(np.int64), \
                                    variant_indices.astype(np.int64))

    # translate from A indices to sample indices and filter out non-sample indices
    cdef long i, j, k
    cdef long n = A.shape[0]
    cdef long translated_idx
    
    j = 0
    k = 0  # counts sample indices found
    for i in range(len(indptrs) - 1):
        while j < indptrs[i + 1]:
            translated_idx = n - indices[j] - 1
            assert translated_idx >= 0
            if translated_idx < num_samples:
                indices[k] = translated_idx
                k += 1
            j += 1
        indptrs[i + 1] = k

    for i in range(num_samples):
        assert A.indptr[n - i - 1] == A.indptr[n - i]

    # Trim indices to only the sample indices we found
    indices = np.asarray(indices[:k])
    indptrs = np.asarray(indptrs)
    return csc_matrix((np.ones_like(indices), indices, indptrs), shape=(num_samples, len(variant_indices)))



cdef tuple _get_carriers(long[:] indices, long[:] indptrs, long[:] variants):
    cdef long initial_size = len(variants) * 32
    cdef Stack leaves_visited = Stack(initial_size)
    cdef long[:] result_indptrs = np.zeros(len(variants)+1, dtype=np.int64)
    cdef IntegerSet visited = IntegerSet(len(indptrs) - 1)

    cdef int i
    for i in range(len(variants)):
        visited.clear()
        _dfs(variants[i], leaves_visited, indices, indptrs, visited)
        result_indptrs[i + 1] = leaves_visited.length
    
    cdef long n = leaves_visited.length
    cdef long[:] result_indices = np.zeros(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        result_indices[i] = leaves_visited.pop()
    assert leaves_visited.length == 0

    return result_indices, result_indptrs



cdef void _dfs(long node, Stack leaves_visited, long[:] indices, long[:] indptr, IntegerSet visited):
    if visited.contains(node):
        return
    visited.add(node)
    
    assert node < len(indptr)-1
    cdef long[:] neighbors = indices[indptr[node]:indptr[node+1]]
    
    if len(neighbors) == 0:
        leaves_visited.push(node)
        return
    
    cdef int i
    for i in range(len(neighbors)):
        _dfs(neighbors[i], leaves_visited, indices, indptr, visited)

    
