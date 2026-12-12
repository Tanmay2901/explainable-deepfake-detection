import numpy as np


def mask_to_binary(mask_frame, threshold=128):
    """Turn a (possibly compressed) mask frame into True/False per pixel."""

    mask = np.asarray(mask_frame)
    if mask.ndim == 3:
        mask = mask.mean(axis=2)
    return mask > threshold


def changed_pixels(real, fake, threshold=30):
    """True where the fake frame differs noticeably from the real frame."""
    if real.shape != fake.shape:
        raise ValueError(
            f"Frames differ in shape: {real.shape} vs {fake.shape}")

    diff = np.abs(real.astype(np.int16) - fake.astype(np.int16))
    biggest = diff.max(axis=2)
    return biggest > threshold


def edit_overlap(changed, mask):
    """How well the changed pixels and the edit mask line up.

    inside:   of the pixels that changed, the share that fall inside the mask
    coverage: of the mask's pixels, the share that actually changed
    """
    both = int((changed & mask).sum())
    n_changed = int(changed.sum())
    n_mask = int(mask.sum())
    return {
        "inside": both / n_changed if n_changed else 0.0,
        "coverage": both / n_mask if n_mask else 0.0,
    }
