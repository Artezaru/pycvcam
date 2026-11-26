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

from ..core.distortion import Distortion


class NoDistortion(Distortion):
    r"""
    Identity distortion model.

    This class represents a degenerate distortion transformation where no
    distortion is applied. Normalized camera coordinates are returned
    unchanged as distorted points.

    .. note::

        This transformation corresponds to the middle stage of the camera
        projection pipeline:

        ``world_points → camera_points → normalized_points → distorted_points → image_points``

        In this model, the distortion step is simply the identity mapping.

    Let :math:`\vec{x}_n = (x_n, y_n)` be a point in normalized camera
    coordinates. The corresponding distorted point
    :math:`\vec{x}_d = (x_d, y_d)` is defined as

    .. math::

        \vec{x}_d = \vec{x}_n

    meaning that the normalized coordinates are directly interpreted as
    distorted points.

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
        self, normalized_points: numpy.ndarray, *, dx=False, dp=False
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the identity distortion transformation.

        This method maps normalized camera coordinates directly to
        distorted coordinates without modification.

        Let :math:`\vec{x}_d = (x_n, y_n)` be a point in normalized
        camera coordinates. The corresponding distorted point :math:`\vec{x}_d`
        is defined as

        .. math::

            \vec{x}_d = \vec{x}_n

        meaning that the normalized coordinates are returned unchanged.

        Since this model has no distortion parameters:

        - the Jacobian with respect to the input points is the identity matrix,
        - the Jacobian with respect to the parameters is empty.

        .. warning::

            This method is intended for internal use. It should normally be
            accessed through :meth:`pycvcam.Transform.transform`.

        Parameters
        ----------
        normalized_points : numpy.ndarray
            Normalized camera coordinates.
            Shape ``(n_points, 2)``.

        dx : bool, optional
            If ``True``, compute the Jacobian with respect to the input points.

        dp : bool, optional
            If ``True``, compute the Jacobian with respect to the parameters.

        Returns
        -------
        distorted_points : numpy.ndarray
            Distorted normalized camera coordinates identical to the input points.
            Shape ``(n_points, 2)``.

        jacobian_dx : Optional[numpy.ndarray]
            Jacobian of the output points with respect to the input points.
            Shape ``(n_points, 2, 2)`` if ``dx=True``, otherwise ``None``.

        jacobian_dp : Optional[numpy.ndarray]
            Jacobian of the output points with respect to the parameters.
            Shape ``(n_points, 2, 0)`` if ``dp=True``, otherwise ``None``.
        """
        distorted_points = normalized_points.copy()  # shape (n_points, 2)
        jacobian_dx = None  # shape (n_points, 2, 2)
        jacobian_dp = None  # shape (n_points, 2, n_params)
        if dx:
            jacobian_dx = numpy.zeros(
                (distorted_points.shape[0], 2, 2), dtype=numpy.float64
            )  # shape (n_points, 2, 2)
            jacobian_dx[:, 0, 0] = 1.0
            jacobian_dx[:, 1, 1] = 1.0
        if dp:
            jacobian_dp = numpy.empty(
                (distorted_points.shape[0], 2, 0), dtype=numpy.float64
            )  # shape (n_points, 2, 0)
        return distorted_points, jacobian_dx, jacobian_dp

    def _inverse_transform(
        self, distorted_points: numpy.ndarray, *, dx=False, dp=False
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the inverse of the identity distortion transformation.

        This method maps distorted normalized camera coordinates directly back to
        normalized camera coordinates without modification.

        Let :math:`\vec{x}_d = (x_d, y_d)` be a point in distorted normalized camera
        coordinates. The corresponding normalized camera point :math:`\vec{x}_n` is
        defined as

        .. math::

            \vec{x}_n = \vec{x}_d

        meaning that the distorted coordinates are returned unchanged.

        Since this model has no distortion parameters:

        - the Jacobian with respect to the input points is the identity matrix,
        - the Jacobian with respect to the parameters is empty.

        .. warning::

            This method is intended for internal use. It should normally be
            accessed through :meth:`pycvcam.Transform.inverse_transform`.

        Parameters
        ----------
        distorted_points : numpy.ndarray
            Distorted normalized camera coordinates.
            Shape ``(n_points, 2)``.

        dx : bool, optional
            If ``True``, compute the Jacobian with respect to the input points.

        dp : bool, optional
            If ``True``, compute the Jacobian with respect to the parameters.

        Returns
        -------
        normalized_points : numpy.ndarray
            Normalized camera coordinates identical to the input distorted points.
            Shape ``(n_points, 2)``.

        jacobian_dx : Optional[numpy.ndarray]
            Jacobian of the output points with respect to the input points.
            Shape ``(n_points, 2, 2)`` if ``dx=True``, otherwise ``None``.

        jacobian_dp : Optional[numpy.ndarray]
            Jacobian of the output points with respect to the parameters.
            Shape ``(n_points, 2, 0)`` if ``dp=True``, otherwise ``None``.
        """
        return self._transform(distorted_points, dx=dx, dp=dp)
