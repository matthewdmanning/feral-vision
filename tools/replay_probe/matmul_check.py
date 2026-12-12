"""Check a small float32 matrix product against an einsum reference.

HEStain computes ``stain_matrix @ stain_matrix.T`` on a 2 x 3 float32 matrix.
Under ``qemu-aarch64 -cpu max`` that product returned near-zero values while
Neoverse-N1/V1 CPU models and x86-64 returned the right ones. Run this on any
machine to see whether its NumPy BLAS has the fault::

    python matmul_check.py
"""

import numpy as np

STAIN = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])


def check(dtype: type) -> bool:
    """Return whether ``a @ a.T`` matches ``einsum`` for ``dtype``.

    Parameters
    ----------
    dtype : type
        NumPy floating type to test.

    Returns
    -------
    bool
        True when the BLAS result matches the reference.
    """
    a = STAIN.astype(dtype)
    product = a @ a.T
    ok = bool(np.allclose(product, np.einsum("ij,kj->ik", a, a)))
    print(
        f"{np.dtype(dtype).name}: {product.ravel().tolist()} {'ok' if ok else 'WRONG'}"
    )
    return ok


if __name__ == "__main__":
    results = [check(np.float32), check(np.float64)]
    np.show_runtime()
    raise SystemExit(0 if all(results) else 1)
