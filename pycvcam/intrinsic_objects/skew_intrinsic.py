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

from __future__ import annotations
from typing import ClassVar, Optional, Tuple, Dict, List
from numpy.typing import ArrayLike
from numbers import Real
import numpy

from ..core.intrinsic import Intrinsic


class SkewIntrinsic(Intrinsic):
    r"""
    Subclass of the :class:`pycvcam.core.Intrinsic` class that represents the OpenCV
    intrinsic model with skew parameter.

    .. note::

        This class represents the intrinsic transformation, which is the last step of the 
        process from the ``world_points`` to the ``image_points``.

    Let :math:`\vec{x}_d = (x_d, y_d)` be a point in distorted normalized
    camera coordinates. The corresponding image point
    :math:`\vec{x}_i = (x_i, y_i)` is obtained using the intrinsic matrix
    :math:`K`:

    .. math::

        \vec{x}_i = K \vec{x}_d

    where the intrinsic matrix is defined as

    .. math::

        K =
        \begin{bmatrix}
        f_x & s & c_x \\
        0 & f_y & c_y \\
        0 & 0 & 1
        \end{bmatrix}

    with

    - :math:`f_x, f_y` the focal lengths expressed in pixels,
    - :math:`c_x, c_y` the principal point coordinates in pixels,
    - :math:`s` the skew parameter.

    .. note::

        If no distortion model is used, the distorted coordinates
        :math:`\vec{x}_d` are identical to the normalized coordinates
        :math:`\vec{x}_n`.

    The transformation is parameterized by **5 parameters** and **0 constants**:

    - focal length parameters :math:`(f_x, f_y)`
    - principal point parameters :math:`(c_x, c_y)`
    - skew parameter :math:`s`

    Two shorthand views of the Jacobian matrix are available in the result
    object:

    - ``jacobian_df`` :
      Jacobian of the image points with respect to the focal lengths.
      Shape ``(..., 2, 2)`` corresponding to :math:`(f_x, f_y)`.

    - ``jacobian_dc`` :
      Jacobian of the image points with respect to the principal point.
      Shape ``(..., 2, 2)`` corresponding to :math:`(c_x, c_y)`.
      
    - ``jacobian_ds`` :
      Jacobian of the image points with respect to the skew parameter.
      Shape ``(..., 2, 1)`` corresponding to :math:`s`.

    .. note::

        The class can be instantiated in two ways:

        - providing the parameters directly as a numpy array of shape ``(5,)``
          containing ``(f_x, f_y, c_x, c_y, s)``,
        - using the :meth:`from_matrix` class method to initialize the
          transformation from an intrinsic matrix.


    Parameters
    ----------
    parameters : Optional[ArrayLike]
        Intrinsic parameters of shape ``(5,)`` ordered as
        ``(f_x, f_y, c_x, c_y, s)``.
        
    """

    __slots__ = ["_fx", "_fy", "_cx", "_cy", "_s"]
    _n_params: ClassVar[int] = 5
    _n_constants: ClassVar[int] = 0

    def __init__(
        self,
        parameters: Optional[ArrayLike] = None,
        constants: Optional[None] = None,
    ) -> None:
        super().__init__(parameters=parameters, constants=None)

    # =============================================
    # Overwrite some properties from the base class
    # =============================================
    def _get_jacobian_shorthands(self) -> Dict[str, Tuple[int, int, Optional[str]]]:
        r"""
        Short-hand notation for the Jacobian matrices with respect to the intrinsic parameters.

        - ``df``: The Jacobian of the normalized points with respect to the focal length parameters.
          It has shape (..., 2, 2), where the last dimension represents (df_x, df_y).
        - ``dc``: The Jacobian of the normalized points with respect to the principal point parameters.
          It has shape (..., 2, 2), where the last dimension represents (dc_x, dc_y).
        - ``ds``: The Jacobian of the normalized points with respect to the skew parameter.

        Returns
        -------
        Dict[str, Tuple[int, int, Optional[str]]]
            A dictionary where keys are names of the custom Jacobian views and values are tuples containing:

            - start index (int): The starting index of the parameters to include in the custom Jacobian view.
            - end index (int): The ending index of the parameters to include in the custom Jacobian view.
            - doc (Optional[str]): A documentation string for the custom Jacobian view.
        """
        return {
            "df": (
                0,
                2,
                "Jacobian of the image points with respect to the focal length parameters (fx, fy)",
            ),
            "dc": (
                2,
                4,
                "Jacobian of the image points with respect to the principal point parameters (cx, cy)",
            ),
            "ds": (
                4,
                5,
                "Jacobian of the image points with respect to the skew parameter (s)",
            ),
        }

    @property
    def n_params(self) -> int:
        return self._n_params

    @property
    def n_constants(self) -> int:
        return self._n_constants

    @property
    def parameters(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] the parameters of the intrinsic transformation.

        The parameters are a numpy array of shape (5,) representing the focal length, principal point, and skew.

        .. seealso::

            - :meth:`pycvcam.Cv2Intrinsic.focal_length_x` or ``fx`` to get the focal length in pixels in x direction.
            - :meth:`pycvcam.Cv2Intrinsic.focal_length_y` or ``fy`` to get the focal length in pixels in y direction.
            - :meth:`pycvcam.Cv2Intrinsic.principal_point_x` or ``cx`` to get the principal point in pixels in x direction.
            - :meth:`pycvcam.Cv2Intrinsic.principal_point_y` or ``cy`` to get the principal point in pixels in y direction.
            - :meth:`pycvcam.SkewIntrinsic.skew` or ``s`` to get the skew parameter.


        Parameters
        ----------
        value : Optional[ArrayLike]
            The parameters of the intrinsic transformation. It should be a 1D array of shape (5,) ordered as (fx, fy, cx, cy, s).


        Returns
        -------
        Optional[numpy.ndarray]
            The parameters of the intrinsic transformation. Shape (5,) or None if not set.
        """
        if (
            self._fx is None
            or self._fy is None
            or self._cx is None
            or self._cy is None
            or self._s is None
        ):
            return None
        return numpy.array(
            [self._fx, self._fy, self._cx, self._cy, self._s], dtype=numpy.float64
        )

    @parameters.setter
    def parameters(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            self._fx = None
            self._fy = None
            self._cx = None
            self._cy = None
            self._s = None
            return
        value = numpy.asarray(value, dtype=numpy.float64).flatten()
        if value.shape != (5,):
            raise ValueError("Parameters must be a 1D array of shape (5,).")
        if not numpy.isfinite(value).all():
            raise ValueError("Parameters must be a finite 1D array of shape (5,).")
        self._fx = value[0]
        self._fy = value[1]
        self._cx = value[2]
        self._cy = value[3]
        self._s = value[4]

    @property
    def parameter_names(self) -> List[str]:
        r"""
        [Get] the names of the parameters of the intrinsic transformation : ["fx", "fy", "cx", "cy", "s"]

        Returns
        -------
        List[str]
            The names of the parameters of the intrinsic transformation.
        """
        return ["fx", "fy", "cx", "cy", "s"]

    # =============================================
    # Focal length
    # =============================================
    @property
    def focal_length_x(self) -> Optional[float]:
        r"""
        [Get/Set] the focal length ``fx`` of the intrinsic transformation.

        The focal length is a float representing the focal length of the camera in pixels in x direction.

        This parameter is the component K[0, 0] of the intrinsic matrix K of the camera.

        .. note::

            An alias for ``focal_length_x`` is ``fx``.

        .. seealso::

            - :meth:`pycvcam.SkewIntrinsic.focal_length_y` or ``fy`` to set the focal length in pixels in y direction.


        Parameters
        ----------
        value : Optional[Real]
            The focal length of the camera in pixels in x direction. It should be a positive finite number or None to unset.


        Returns
        -------
        Optional[float]
            The focal length of the camera in pixels in x direction. (or None if not set)
        """
        return self._fx

    @focal_length_x.setter
    def focal_length_x(self, fx: Optional[Real]) -> None:
        if fx is None or numpy.isnan(fx):
            self._fx = None
            return
        if not isinstance(fx, Real):
            raise ValueError("Focal length in pixels in x direction must be a number.")
        if not numpy.isfinite(fx):
            raise ValueError(
                "Focal length in pixels in x direction must be a finite number."
            )
        if fx <= 0:
            raise ValueError(
                "Focal length in pixels in x direction must be greater than 0."
            )
        self._fx = float(fx)

    @property
    def fx(self) -> float:
        return self.focal_length_x

    @fx.setter
    def fx(self, fx: Optional[Real]) -> None:
        self.focal_length_x = fx

    @property
    def focal_length_y(self) -> Optional[float]:
        r"""
        [Get/Set] the focal length ``fy`` of the intrinsic transformation.

        The focal length is a float representing the focal length of the camera in pixels in y direction.

        This parameter is the component K[1, 1] of the intrinsic matrix K of the camera.

        .. note::

            An alias for ``focal_length_y`` is ``fy``.

        .. seealso::

            - :meth:`pycvcam.SkewIntrinsic.focal_length_x` or ``fx`` to set the focal length in pixels in x direction.


        Parameters
        ----------
        value : Optional[Real]
            The focal length of the camera in pixels in y direction. It should be a positive finite number or None to unset.


        Returns
        -------
        Optional[float]
            The focal length of the camera in pixels in y direction. (or None if not set)
        """
        return self._fy

    @focal_length_y.setter
    def focal_length_y(self, fy: Optional[Real]) -> None:
        if fy is None or numpy.isnan(fy):
            self._fy = None
            return
        if not isinstance(fy, Real):
            raise ValueError("Focal length in pixels in y direction must be a number.")
        if not numpy.isfinite(fy):
            raise ValueError(
                "Focal length in pixels in y direction must be a finite number."
            )
        if fy <= 0:
            raise ValueError(
                "Focal length in pixels in y direction must be greater than 0."
            )
        self._fy = float(fy)

    @property
    def fy(self) -> float:
        return self.focal_length_y

    @fy.setter
    def fy(self, fy: Optional[Real]) -> None:
        self.focal_length_y = fy

    # =============================================
    # Principal point
    # =============================================
    @property
    def principal_point_x(self) -> Optional[float]:
        r"""
        [Get/Set] the principal point ``cx`` of the intrinsic transformation.

        The principal point is a float representing the principal point of the camera in pixels in x direction.

        This parameter is the component K[0, 2] of the intrinsic matrix K of the camera.

        .. note::

            An alias for ``principal_point_x`` is ``cx``.

        .. seealso::

            - :meth:`pycvcam.SkewIntrinsic.principal_point_y` or ``cy`` to set the principal point in pixels in y direction.


        Parameters
        ----------
        value : Optional[Real]
            The principal point of the camera in pixels in x direction. It should be a finite number or None to unset.


        Returns
        -------
        Optional[float]
            The principal point of the camera in pixels in x direction. (or None if not set)
        """
        return self._cx

    @principal_point_x.setter
    def principal_point_x(self, cx: Optional[Real]) -> None:
        if cx is None or numpy.isnan(cx):
            self._cx = None
            return
        if not isinstance(cx, Real):
            raise ValueError(
                "Principal point in pixels in x direction must be a number."
            )
        if not numpy.isfinite(cx):
            raise ValueError(
                "Principal point in pixels in x direction must be a finite number."
            )
        self._cx = float(cx)

    @property
    def cx(self) -> float:
        return self.principal_point_x

    @cx.setter
    def cx(self, cx: Optional[Real]) -> None:
        self.principal_point_x = cx

    @property
    def principal_point_y(self) -> Optional[float]:
        r"""
        [Get/Set] the principal point ``cy`` of the intrinsic transformation.

        The principal point is a float representing the principal point of the camera in pixels in y direction.

        This parameter is the component K[1, 2] of the intrinsic matrix K of the camera.

        .. note::

            An alias for ``principal_point_y`` is ``cy``.

        .. seealso::

            - :meth:`pycvcam.SkewIntrinsic.principal_point_x` or ``cx`` to set the principal point in pixels in x direction.


        Parameters
        ----------
        value : Optional[Real]
            The principal point of the camera in pixels in y direction. It should be a finite number or None to unset.


        Returns
        -------
        Optional[float]
            The principal point of the camera in pixels in y direction. (or None if not set)
        """
        return self._cy

    @principal_point_y.setter
    def principal_point_y(self, cy: Optional[Real]) -> None:
        if cy is None or numpy.isnan(cy):
            self._cy = None
            return
        if not isinstance(cy, Real):
            raise ValueError(
                "Principal point in pixels in y direction must be a number."
            )
        if not numpy.isfinite(cy):
            raise ValueError(
                "Principal point in pixels in y direction must be a finite number."
            )
        self._cy = float(cy)

    @property
    def cy(self) -> float:
        return self.principal_point_y

    @cy.setter
    def cy(self, cy: Optional[Real]) -> None:
        self.principal_point_y = cy

    # =============================================
    # Skew
    # =============================================
    @property
    def skew(self) -> Optional[float]:
        r"""
        [Get/Set] the skew parameter ``s`` of the intrinsic transformation.

        The skew parameter is a float representing the skew of the camera.

        This parameter is the component K[0, 1] of the intrinsic matrix K of the camera.

        .. note::

            An alias for ``skew`` is ``s``.


        Parameters
        ----------
        value : Optional[Real]
            The skew parameter of the camera. It should be a finite number or None to unset.


        Returns
        -------
        Optional[float]
            The skew parameter of the camera. (or None if not set)
        """
        return self._s

    @skew.setter
    def skew(self, s: Optional[Real]) -> None:
        if s is None or numpy.isnan(s):
            self._s = None
            return
        if not isinstance(s, Real):
            raise ValueError("Skew parameter must be a number.")
        if not numpy.isfinite(s):
            raise ValueError("Skew parameter must be a finite number.")
        self._s = float(s)

    @property
    def s(self) -> float:
        return self.skew

    @s.setter
    def s(self, s: Optional[Real]) -> None:
        self.skew = s

    # =============================================
    # Intrinsic matrix
    # =============================================
    @property
    def intrinsic_matrix(self) -> Optional[numpy.ndarray]:
        r"""
        Get or set the intrinsic matrix of the intrinsic transformation.

        The intrinsic matrix is a 3x3 matrix representing the intrinsic parameters of the camera.

        .. math::

            K = \begin{bmatrix}
            f_x & s & c_x \\
            0 & f_y & c_y \\
            0 & 0 & 1
            \end{bmatrix}

        .. note::

            An alias for ``intrinsic_matrix`` is ``K``.

        .. seealso::

            - :meth:`pycvcam.SkewIntrinsic.intrinsic_vector` or ``k`` to get the intrinsic vector of the camera.
            
            
        Parameters
        ----------
        value : Optional[ArrayLike]
            The intrinsic matrix of the camera. It should be a 3x3 numpy array or None to unset.
            
            
        Returns
        -------
        Optional[numpy.ndarray]
            The intrinsic matrix of the camera. (or None if one of the parameters is not set)
        """
        if (
            self._fx is None
            or self._fy is None
            or self._cx is None
            or self._cy is None
            or self._s is None
        ):
            return None
        return numpy.array(
            [[self._fx, self._s, self._cx], [0, self._fy, self._cy], [0, 0, 1]],
            dtype=numpy.float64,
        )

    @intrinsic_matrix.setter
    def intrinsic_matrix(self, intrinsic_matrix: Optional[ArrayLike]) -> None:
        if intrinsic_matrix is None:
            self._fx = None
            self._fy = None
            self._cx = None
            self._cy = None
            self._s = None
            return
        intrinsic_matrix = numpy.asarray(intrinsic_matrix, dtype=numpy.float64)
        if intrinsic_matrix.shape != (3, 3):
            raise ValueError("Intrinsic matrix must be a 3x3 matrix.")
        if (
            abs(intrinsic_matrix[1, 0]) > 1e-6
            or abs(intrinsic_matrix[2, 0]) > 1e-6
            or abs(intrinsic_matrix[2, 1]) > 1e-6
        ):
            raise ValueError(
                "Some coefficients of the intrinsic matrix are unexpected."
            )
        # Set the intrinsic parameters
        self.fx = intrinsic_matrix[0, 0]
        self.fy = intrinsic_matrix[1, 1]
        self.cx = intrinsic_matrix[0, 2]
        self.cy = intrinsic_matrix[1, 2]
        self.s = intrinsic_matrix[0, 1]

    @property
    def K(self) -> Optional[numpy.ndarray]:
        return self.intrinsic_matrix

    @K.setter
    def K(self, intrinsic_matrix: Optional[ArrayLike]) -> None:
        self.intrinsic_matrix = intrinsic_matrix

    # =============================================
    # Intrinsic vector
    # =============================================
    @property
    def intrinsic_vector(self) -> Optional[numpy.ndarray]:
        r"""
        Get or set the intrinsic vector of the intrinsic transformation.

        The intrinsic vector is a 5x1 vector representing the intrinsic parameters of the camera.

        .. math::

            \begin{bmatrix}
            f_x \\
            f_y \\
            c_x \\
            c_y \\
            s
            \end{bmatrix}

        .. note::

            An alias for ``intrinsic_vector`` is ``k``.

        .. seealso::

            - :meth:`pycvcam.SkewIntrinsic.intrinsic_matrix` or ``K`` to set the intrinsic matrix of the camera.
            
        
        Parameters
        ----------
        value : Optional[ArrayLike]
            The intrinsic vector of the camera. It should be a 1D numpy array of shape (5,) ordered as (fx, fy, cx, cy, s) or None to unset.
            

        Returns
        -------
        Optional[numpy.ndarray]
            The intrinsic vector of the camera. (or None if one of the parameters is not set)
        """
        return self.parameters

    @intrinsic_vector.setter
    def intrinsic_vector(self, intrinsic_vector: Optional[ArrayLike]) -> None:
        self.parameters = intrinsic_vector

    @property
    def k(self) -> Optional[numpy.ndarray]:
        return self.intrinsic_vector

    @k.setter
    def k(self, intrinsic_vector: Optional[ArrayLike]) -> None:
        self.intrinsic_vector = intrinsic_vector

    # =============================================
    # Instantiation methods
    # =============================================
    @classmethod
    def from_matrix(cls, intrinsic_matrix: ArrayLike) -> SkewIntrinsic:
        r"""
        Class method to create a SkewIntrinsic object from an intrinsic matrix.

        Parameters
        ----------
        intrinsic_matrix : ArrayLike
            The intrinsic matrix of the camera. It should be a 3x3 array-like object.

        Returns
        -------
        SkewIntrinsic
            A new instance of the SkewIntrinsic class with the specified intrinsic matrix.

        Examples
        --------
        Create an intrinsic object with a given intrinsic matrix:

        .. code-block:: python

            import numpy as np
            from pycvcam import SkewIntrinsic

            intrinsic_matrix = numpy.array([[1000, 0.5, 320],
                                         [0, 1000, 240],
                                         [0, 0, 1]])
            intrinsic = SkewIntrinsic.from_matrix(intrinsic_matrix)

        """
        intrinsic = cls()
        intrinsic.intrinsic_matrix = intrinsic_matrix
        return intrinsic

    @classmethod
    def from_vector(cls, intrinsic_vector: ArrayLike) -> SkewIntrinsic:
        r"""
        Class method to create a SkewIntrinsic object from an intrinsic vector.

        Parameters
        ----------
        intrinsic_vector : ArrayLike
            The intrinsic vector of the camera. It should be a 1D array-like object of shape (5,) ordered as (fx, fy, cx, cy, s).

        Returns
        -------
        SkewIntrinsic
            A new instance of the SkewIntrinsic class with the specified intrinsic vector.

        Examples
        --------
        Create an intrinsic object with a given intrinsic vector:

        .. code-block:: python

            import numpy as np
            from pycvcam import SkewIntrinsic

            intrinsic_vector = numpy.array([1000, 1000, 320, 240, 0.5])
            intrinsic = SkewIntrinsic.from_vector(intrinsic_vector)

        """
        intrinsic = cls()
        intrinsic.parameters = intrinsic_vector
        return intrinsic

    # =============================================
    # Transform methods
    # =============================================
    def _transform(
        self, distorted_points: numpy.ndarray, *, dx: bool = False, dp: bool = False
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the intrinsic projection from distorted normalized coordinates
        to image pixel coordinates.

        Let :math:`\vec{x}_d = (x_d, y_d)` be a point in distorted normalized
        camera coordinates. The corresponding image point
        :math:`\vec{x}_i = (x_i, y_i)` is obtained using the intrinsic parameters
        :math:`(f_x, f_y, c_x, c_y, s)`:

        .. math::

            x_i = f_x \cdot x_d + s \cdot y_d + c_x

        .. math::

            y_i = f_y \cdot y_d + c_y

        The Jacobian with respect to the distorted points has shape
        ``(n_points, 2, 2)`` and corresponds to

        .. math::

            \frac{\partial \vec{x}_i}{\partial \vec{x}_d}

        The Jacobian with respect to the intrinsic parameters has shape
        ``(n_points, 2, 5)`` and corresponds to

        .. math::

            \frac{\partial \vec{x}_i}{\partial (f_x, f_y, c_x, c_y, s)}

        .. warning::

            This method is intended for internal use. It should normally be
            called through :meth:`pycvcam.core.Transform.transform`.

        Parameters
        ----------
        distorted_points : numpy.ndarray
            Distorted normalized camera coordinates.
            Shape ``(n_points, 2)``.

        dx : bool, optional
            If ``True``, compute the Jacobian with respect to the input points.

        dp : bool, optional
            If ``True``, compute the Jacobian with respect to the intrinsic
            parameters.

        Returns
        -------
        image_points : numpy.ndarray
            Image coordinates computed from the intrinsic projection.
            Shape ``(n_points, 2)``.

        jacobian_dx : Optional[numpy.ndarray]
            Jacobian of the image points with respect to the distorted points.
            Shape ``(n_points, 2, 2)`` if ``dx=True``, otherwise ``None``.

        jacobian_dp : Optional[numpy.ndarray]
            Jacobian of the image points with respect to the intrinsic
            parameters.
            Shape ``(n_points, 2, 5)`` if ``dp=True``, otherwise ``None``.
        """
        # Extract the useful coordinates
        x_D = distorted_points[:, 0]  # shape (n_points,)
        y_D = distorted_points[:, 1]  # shape (n_points,)

        # Compute the image points
        x_I = self._fx * x_D + self._s * y_D + self._cx  # shape (n_points,)
        y_I = self._fy * y_D + self._cy  # shape (n_points,)

        image_points_flat = numpy.empty(distorted_points.shape)  # shape (n_points, 2)
        image_points_flat[:, 0] = x_I  # shape (n_points,)
        image_points_flat[:, 1] = y_I  # shape (n_points,)

        # Compute the jacobian with respect to the distorted points
        if dx:
            jacobian_flat_dx = numpy.empty(
                (*distorted_points.shape, 2), dtype=numpy.float64
            )  # shape (n_points, 2, 2)
            jacobian_flat_dx[:, 0, 0] = self._fx  # shape (n_points,)
            jacobian_flat_dx[:, 0, 1] = self._s  # shape (n_points,)
            jacobian_flat_dx[:, 1, 0] = 0.0  # shape (n_points,)
            jacobian_flat_dx[:, 1, 1] = self._fy  # shape (n_points,)
        else:
            jacobian_flat_dx = None

        # Compute the jacobian with respect to the intrinsic parameters
        if dp:
            jacobian_flat_dp = numpy.empty(
                (*distorted_points.shape, 5), dtype=numpy.float64
            )  # shape (n_points, 2, 5)
            jacobian_flat_dp[:, 0, 0] = x_D  # shape (n_points,)
            jacobian_flat_dp[:, 0, 1] = 0.0  # shape (n_points,)
            jacobian_flat_dp[:, 0, 2] = 1.0  # shape (n_points,)
            jacobian_flat_dp[:, 0, 3] = 0.0  # shape (n_points,)
            jacobian_flat_dp[:, 0, 4] = y_D  # shape (n_points,)

            jacobian_flat_dp[:, 1, 0] = 0.0  # shape (n_points,)
            jacobian_flat_dp[:, 1, 1] = y_D  # shape (n_points,)
            jacobian_flat_dp[:, 1, 2] = 0.0  # shape (n_points,)
            jacobian_flat_dp[:, 1, 3] = 1.0  # shape (n_points,)
            jacobian_flat_dp[:, 1, 4] = 0.0  # shape (n_points,)
        else:
            jacobian_flat_dp = None

        return image_points_flat, jacobian_flat_dx, jacobian_flat_dp

    def _inverse_transform(
        self, image_points: numpy.ndarray, *, dx: bool = False, dp: bool = False
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Apply the inverse of the intrinsic projection from image pixel coordinates
        to distorted normalized coordinates.

        Let :math:`\vec{x}_i = (x_i, y_i)` be a point in image coordinates. The
        corresponding distorted normalized camera point :math:`\vec{x}_d` is
        obtained using the intrinsic parameters
        :math:`(f_x, f_y, c_x, c_y)`:

        .. math::

            x_d = \frac{x_i - s \cdot \left(\frac{y_i - c_y}{f_y}\right) - c_x}{f_x}

        .. math::

            y_d = \frac{y_i - c_y}{f_y}

        The Jacobian with respect to the distorted points has shape
        ``(n_points, 2, 2)`` and corresponds to

        .. math::

            \frac{\partial \vec{x}_d}{\partial \vec{x}_i}

        The Jacobian with respect to the intrinsic parameters has shape
        ``(n_points, 2, 5)`` and corresponds to

        .. math::

            \frac{\partial \vec{x}_d}{\partial (f_x, f_y, c_x, c_y, s)}

        .. warning::

            This method is intended for internal use. It should normally be
            called through :meth:`pycvcam.core.Transform.transform`.

        Parameters
        ----------
        distorted_points : numpy.ndarray
            Distorted normalized camera coordinates.
            Shape ``(n_points, 2)``.

        dx : bool, optional
            If ``True``, compute the Jacobian with respect to the input points.

        dp : bool, optional
            If ``True``, compute the Jacobian with respect to the intrinsic
            parameters.

        Returns
        -------
        image_points : numpy.ndarray
            Image coordinates computed from the intrinsic projection.
            Shape ``(n_points, 2)``.

        jacobian_dx : Optional[numpy.ndarray]
            Jacobian of the image points with respect to the distorted points.
            Shape ``(n_points, 2, 2)`` if ``dx=True``, otherwise ``None``.

        jacobian_dp : Optional[numpy.ndarray]
            Jacobian of the image points with respect to the intrinsic
            parameters.
            Shape ``(n_points, 2, 5)`` if ``dp=True``, otherwise ``None``.
        """
        # Extract the useful coordinates
        x_I = image_points[:, 0]  # shape (n_points,)
        y_I = image_points[:, 1]  # shape (n_points,)

        # Compute the distorted points
        x_D = (
            x_I - self._s * (y_I - self._cy) / self._fy - self._cx
        ) / self._fx  # shape (n_points,)
        y_D = (y_I - self._cy) / self._fy  # shape (n_points,)

        distorted_points_flat = numpy.empty(image_points.shape)  # shape (n_points, 2)
        distorted_points_flat[:, 0] = x_D  # shape (n_points,)
        distorted_points_flat[:, 1] = y_D  # shape (n_points,)

        # Compute the jacobian with respect to the image points
        if dx:
            jacobian_flat_dx = numpy.empty(
                (*image_points.shape, 2), dtype=numpy.float64
            )  # shape (n_points, 2, 2)
            jacobian_flat_dx[:, 0, 0] = 1.0 / self._fx  # shape (n_points,)
            jacobian_flat_dx[:, 0, 1] = -self._s / (
                self._fx * self._fy
            )  # shape (n_points,)
            jacobian_flat_dx[:, 1, 0] = 0.0  # shape (n_points,)
            jacobian_flat_dx[:, 1, 1] = 1.0 / self._fy  # shape (n_points,)
        else:
            jacobian_flat_dx = None

        # Compute the jacobian with respect to the intrinsic parameters
        if dp:
            jacobian_flat_dp = numpy.empty(
                (*image_points.shape, 5), dtype=numpy.float64
            )  # shape (n_points, 2, 5)
            jacobian_flat_dp[:, 0, 0] = -x_D / self._fx  # shape (n_points,)
            jacobian_flat_dp[:, 0, 1] = (
                self._s * y_D / (self._fx * self._fy)
            )  # shape (n_points,)
            jacobian_flat_dp[:, 0, 2] = -1.0 / self._fx  # shape (n_points,)
            jacobian_flat_dp[:, 0, 3] = self._s / (
                self._fx * self._fy
            )  # shape (n_points,)
            jacobian_flat_dp[:, 0, 4] = -y_D / self._fx  # shape (n_points,)

            jacobian_flat_dp[:, 1, 0] = 0.0  # shape (n_points,)
            jacobian_flat_dp[:, 1, 1] = -y_D / self._fy  # shape (n_points,)
            jacobian_flat_dp[:, 1, 2] = 0.0  # shape (n_points,)
            jacobian_flat_dp[:, 1, 3] = -1.0 / self._fy  # shape (n_points,)
            jacobian_flat_dp[:, 1, 4] = 0.0  # shape (n_points,)
        else:
            jacobian_flat_dp = None

        return distorted_points_flat, jacobian_flat_dx, jacobian_flat_dp
