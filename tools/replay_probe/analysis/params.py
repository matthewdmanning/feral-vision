"""Compare applied parameters of two replays of the same item, field by field."""

import numpy as np


def field_differences(ref_params: list, other_params: list) -> list[dict]:
    """Compare applied parameters field by field.

    Parameters
    ----------
    ref_params, other_params : list
        ``[[transform_name, {field: value}], ...]`` as saved by the probe.

    Returns
    -------
    list of dict
        One entry per differing field: ``transform``, ``field``, ``size``
        (number of values), ``max_abs``, ``max_rel`` and ``pct_changed`` for
        numeric fields, or ``ref`` and ``other`` text for anything else.
    """
    rows = []
    for (name, a), (_, b) in zip(ref_params, other_params, strict=True):
        for field in sorted(set(a) | set(b)):
            if a.get(field) == b.get(field):
                continue
            row = {"transform": name, "field": field}
            try:
                x = np.asarray(a[field], dtype=np.float64)
                y = np.asarray(b[field], dtype=np.float64)
                delta = np.abs(x - y)
                row.update(
                    size=int(x.size),
                    max_abs=float(delta.max()),
                    max_rel=float(delta.max() / max(np.abs(x).max(), 1e-12)),
                    pct_changed=float(np.count_nonzero(delta) / delta.size * 100),
                )
            except (KeyError, TypeError, ValueError):
                # Missing, non-numeric or ragged fields are reported as text.
                row.update(ref=str(a.get(field))[:60], other=str(b.get(field))[:60])
            rows.append(row)
    return rows
