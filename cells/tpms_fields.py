"""Vectorized periodic fields; coordinates are angles in radians.

These are the five expressions used in the inverse-homogenization comparison.
A field value is not a geometric distance or a physical sheet thickness.
"""

import numpy as np


def schwarz_p(x, y, z):
    """Return cos(x) + cos(y) + cos(z)."""
    return np.cos(x) + np.cos(y) + np.cos(z)


def schwarz_d(x, y, z):
    """Return cos(x) cos(y) cos(z) - sin(x) sin(y) sin(z)."""
    return np.cos(x) * np.cos(y) * np.cos(z) - np.sin(x) * np.sin(y) * np.sin(z)


def schoen_frd(x, y, z):
    """Return the F-RD expression, with 2 pi times unit coordinates as inputs."""
    cx, cy, cz = np.cos(2 * x), np.cos(2 * y), np.cos(2 * z)
    return 4 * np.cos(x) * np.cos(y) * np.cos(z) - cx * cy - cx * cz - cy * cz


def trigonometric(x, y, z):
    """Return the four-term trigonometric field specified for this comparison."""
    sx, sy, sz = np.sin(x), np.sin(y), np.sin(z)
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    return sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz


def gyroid(x, y, z):
    """Return sin(x) cos(y) + sin(y) cos(z) + sin(z) cos(x)."""
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


TPMS_FIELDS = {
    "schwarz_p": schwarz_p,
    "schwarz_d": schwarz_d,
    "schoen_frd": schoen_frd,
    "trigonometric": trigonometric,
    "gyroid": gyroid,
}
