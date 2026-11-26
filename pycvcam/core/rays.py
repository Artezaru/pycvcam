"""
pycvcam - Python Computer Vision Cameras Operations and Models.
Copyright (C) 2026 Artezaru, artezaru.github@proton.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

from dataclasses import dataclass
from typing import Optional
import numpy


@dataclass(slots=True)
class Rays:
    r"""
    Represents a collection of rays in 3D space.

    This class is returned by the `compute_rays` method of
    :class:`pycvcam.core.Extrinsic`. Each ray corresponds to a normalized
    camera point and is expressed in world coordinates.

    The rays are stored in a NumPy array with shape ``(..., 6)``, where the
    last dimension encodes the ray's **origin** and **direction**:

        (..., 0:3) → origin (x, y, z)
        (..., 3:6) → direction (dx, dy, dz)

    Attributes
    ----------
    rays : numpy.ndarray
        The array of rays in world coordinates. Shape ``(..., 6)``.
    transpose : bool, optional
        If True, the array has shape ``(6, ...)`` instead of ``(..., 6)``.
        This follows the `transpose` option passed during the transformation.

    Notes
    -----
    - The properties ``origins`` and ``directions`` provide convenient access
      to the respective components of the rays.
    - When `transpose=True`, the returned origins and directions have shape
      ``(3, ...)`` instead of ``(..., 3)``.
    """

    rays: numpy.ndarray
    transpose: bool = False

    @property
    def origins(self) -> numpy.ndarray:
        r"""
        The origins of the rays in world coordinates.

        Returns
        -------
        numpy.ndarray
            Origins of the rays. Shape ``(..., 3)`` or ``(3, ...)`` if ``transpose=True``.
        """
        if self.rays is None:
            raise ValueError("Rays are not computed yet.")
        return self.rays[:3, ...] if self.transpose else self.rays[..., :3]

    @property
    def directions(self) -> numpy.ndarray:
        r"""
        The directions of the rays in world coordinates.

        Returns
        -------
        numpy.ndarray
            Directions of the rays. Shape ``(..., 3)`` or ``(3, ...)`` if ``transpose=True``.
        """
        if self.rays is None:
            raise ValueError("Rays are not computed yet.")
        return self.rays[3:, ...] if self.transpose else self.rays[..., 3:]
