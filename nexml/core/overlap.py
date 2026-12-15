"""Validation overlap policies; record IDs must identify observations globally."""

import pandas as pd


def record_ids(values, size, name):
    if values is None:
        raise ValueError(f"{name} required for record overlap policy")
    ids = pd.Index(values)
    if len(ids) != size or ids.hasnans or not ids.is_unique:
        raise ValueError(f"{name} must contain one unique nonmissing ID per row")
    return ids


def independent_rows(
    reference,
    recent,
    validation,
    *,
    reference_ids=None,
    recent_ids=None,
    validation_ids=None,
    policy="feature",
):
    if policy == "record":
        seen = reference_ids
        if recent is not None:
            seen = seen.union(recent_ids)
        return ~validation_ids.isin(seen)
    hashes = set(pd.util.hash_pandas_object(reference, index=False))
    if recent is not None:
        hashes.update(pd.util.hash_pandas_object(recent, index=False))
    return ~pd.util.hash_pandas_object(validation, index=False).isin(hashes).to_numpy()
