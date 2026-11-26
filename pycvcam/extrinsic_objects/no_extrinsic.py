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

from typing import Optional, Tuple, ClassVar
import numpy

from ..core.extrinsic import Extrinsic


class NoExtrinsic(Extrinsic):
    r"""
    Identity extrinsic model.

    This class represents a degenerate extrinsic transformation where no
    extrinsic projection is applied.
    World coordinates are returned unchanged as camera coordinates.

    .. note::

        This transformation corresponds to the last stage of the camera
        projection pipeline:

        ``world_points → camera_points → normalized_points → distorted_points → image_points``

        In this model, the extrinsic transformation is simply the identity
        mapping.

    Let :math:`\vec{X}_w = (X_w, Y_w, Z_w)` be a point in world coordinates.
    The corresponding normalized point is given by :math:`\vec{x}_n = (X_w, Y_w)`,
    simply ignoring the z-coordinate, which is always set to 1 for the normalization plane.

    This model therefore has:

    - **0 parameters**
    - **0 constants**

    """

    _n_params: ClassVar[int] = 0
    _n_constants: ClassVar[int] = 0

    def __init__(
        self, parameters: Optional[None] = None, constants: Optional[None] = None
    ) -> None:
        super().__init__(parameters=parameters, constants=constants)

    # =============================================
    # Overwritten properties
    # =============================================
    @property
    def n_params(self) -> int:
        return self._n_params

    @property
    def n_constants(self) -> int:
        return self._n_constants

    # =============================================
    # Implementing the transform and inverse_transform methods
    # =============================================
    def _transform(
        self, world_points: numpy.ndarray, *, dx=False, dp=False
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the identity extrinsic transformation.

        This method maps world coordinates directly to normalized coordinates without modification.

        Let :math:`\vec{X}_w = (X_w, Y_w, Z_w)` be a point in world coordinates.
        The corresponding normalized point :math:`\vec{x}_n = (x_n, y_n)` is defined as

        .. math::

            \vec{x}_n = (X_w, Y_w)

        meaning that the z-coordinate is ignored for the normalization plane.

        Since this model has no extrinsic parameters:

        - the Jacobian with respect to the input points is the identity matrix,
        - the Jacobian with respect to the parameters is empty.

        .. warning::

            This method is intended for internal use. It should normally be
            accessed through :meth:`pycvcam.Transform.transform`.

        Parameters
        ----------
        world_points : numpy.ndarray
            World coordinates.
            Shape ``(n_points, 3)``.

        dx : bool, optional
            If ``True``, compute the Jacobian with respect to the input points.

        dp : bool, optional
            If ``True``, compute the Jacobian with respect to the parameters.

        Returns
        -------
        normalized_points : numpy.ndarray
            Normalized coordinates identical to the input world points (ignoring the z-coordinate).
            Shape ``(n_points, 2)``.

        jacobian_dx : Optional[numpy.ndarray]
            Jacobian of the output points with respect to the input points.
            Shape ``(n_points, 2, 3)`` if ``dx=True``, otherwise ``None``.

        jacobian_dp : Optional[numpy.ndarray]
            Jacobian of the output points with respect to the parameters.
            Shape ``(n_points, 2, 0)`` if ``dp=True``, otherwise ``None``.
        """
        normalized_points = world_points[:, :2].copy()  # shape (n_points, 2)
        jacobian_dx = None  # shape (n_points, 2, 3)
        jacobian_dp = None  # shape (n_points, 2, n_params)
        if dx:
            jacobian_dx = numpy.zeros(
                (normalized_points.shape[0], 2, 3), dtype=numpy.float64
            )  # shape (n_points, 2, 3)
            jacobian_dx[:, 0, 0] = 1.0
            jacobian_dx[:, 1, 1] = 1.0
        if dp:
            jacobian_dp = numpy.empty(
                (normalized_points.shape[0], 2, 0), dtype=numpy.float64
            )  # shape (n_points, 2, 0)
        return normalized_points, jacobian_dx, jacobian_dp

    def _inverse_transform(
        self, normalized_points: numpy.ndarray, *, dx=False, dp=False
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the inverse of the identity extrinsic transformation.

        This method maps normalized coordinates directly back to world coordinates without modification.

        Let :math:`\vec{x}_n = (x_n, y_n)` be a point in normalized coordinates.
        The corresponding world point :math:`\vec{X}_w = (X_w, Y_w, Z_w)` is defined as

        .. math::

            \vec{X}_w = (x_n, y_n, 1)

        meaning that the z-coordinate is set to 1 for the normalization plane.

        Since this model has no extrinsic parameters:

        - the Jacobian with respect to the input points is the identity matrix,
        - the Jacobian with respect to the parameters is empty.

        .. warning::

            This method is intended for internal use. It should normally be
            accessed through :meth:`pycvcam.Transform.inverse_transform`.

        Parameters
        ----------
        normalized_points : numpy.ndarray
            Normalized coordinates.
            Shape ``(n_points, 2)``.

        dx : bool, optional
            If ``True``, compute the Jacobian with respect to the input points.

        dp : bool, optional
            If ``True``, compute the Jacobian with respect to the parameters.

        Returns
        -------
        world_points : numpy.ndarray
            World coordinates corresponding to the input normalized points (with z=1).
            Shape ``(n_points, 3)``.

        jacobian_dx : Optional[numpy.ndarray]
            Jacobian of the output points with respect to the input points.
            Shape ``(n_points, 3, 2)`` if ``dx=True``, otherwise ``None``.

        jacobian_dp : Optional[numpy.ndarray]
            Jacobian of the output points with respect to the parameters.
            Shape ``(n_points, 3, 0)`` if ``dp=True``, otherwise ``None``.
        """
        world_points = numpy.empty((normalized_points.shape[0], 3), dtype=numpy.float64)
        world_points[:, :2] = normalized_points.copy()  # copy x and y coordinates
        world_points[:, 2] = 1.0  # set z coordinate to 1
        jacobian_dx = None  # shape (n_points, 3, 2)
        jacobian_dp = None  # shape (n_points, 3, n_params)
        if dx:
            jacobian_dx = numpy.zeros(
                (world_points.shape[0], 3, 2), dtype=numpy.float64
            )  # shape (n_points, 3, 2)
            jacobian_dx[:, 0, 0] = 1.0
            jacobian_dx[:, 1, 1] = 1.0
        if dp:
            jacobian_dp = numpy.empty(
                (world_points.shape[0], 3, 0), dtype=numpy.float64
            )  # shape (n_points, 3, 0)
        return world_points, jacobian_dx, jacobian_dp

    # =============================================
    # Implementing the rays computation
    # =============================================
    def _compute_rays(self, normalized_points: numpy.ndarray) -> numpy.ndarray:
        r"""
        Compute rays in world coordinates for the given normalized camera points.

        Each ray consists of an **origin** and a **direction** in 3D space:

        - The **origin** is the normalized point lifted to 3D by adding z = 1.
        - The **direction** is a unit vector along the z-axis (0, 0, 1) in world coordinates.

        Parameters
        ----------
        normalized_points : numpy.ndarray
            The normalized points in the camera coordinate system. Shape (n_points, 2).

        Returns
        -------
        rays : numpy.ndarray
            The rays in the world coordinate system. Shape (n_points, 6).
        """
        rays = numpy.empty((normalized_points.shape[0], 6), dtype=numpy.float64)
        rays[:, :2] = normalized_points.copy()  # copy x and y coordinates
        rays[:, 2] = 1.0  # set z coordinate to 1
        rays[:, 3] = 0.0  # direction x
        rays[:, 4] = 0.0  # direction y
        rays[:, 5] = 1.0  # direction z
        return rays
