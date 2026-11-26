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
from typing import Optional, Tuple, Dict, List, ClassVar
from numpy.typing import ArrayLike
import numpy
from py3dframe import Frame
import cv2

from ..core.extrinsic import Extrinsic


class Cv2Extrinsic(Extrinsic):
    r"""
    Subclass of :class:`pycvcam.Extrinsic` implementing the OpenCV extrinsic camera model.

    This class represents the **extrinsic transformation**, which is the first step in the
    camera projection pipeline from ``world_points`` to ``image_points``.
    The transformation maps points from the **world coordinate system** to the **normalized
    camera coordinate system**.

    Mathematically, given a 3D point in world coordinates:

    .. math::

        \vec{X}_w = (X_w, Y_w, Z_w)^T

    the corresponding point in the camera coordinate system is:

    .. math::

        \vec{X}_c = R \cdot \vec{X}_w + T

    where:

    - :math:`R` is a 3×3 rotation matrix.
    - :math:`T` is a 3×1 translation vector.

    The **normalized coordinates** are then obtained by perspective division:

    .. math::

        \vec{x}_n = \frac{1}{Z_c} \cdot \vec{X}_c

    where :math:`Z_c` is the depth of the point in the camera coordinate system.

    .. note::

        To compute the rotation matrix or vector:

        - Use ``cv2.Rodrigues()`` to convert between rotation vectors and matrices.
        - Or use ``py3dframe.Frame`` (convention 4) for consistent 3D frame handling.

    .. seealso::

        `py3dframe <https://github.com/Artezaru/py3dframe>`_ for frame and rotation vector utilities.

    Parameters
    ----------
    parameters : Optional[ArrayLike]
        The extrinsic parameters as a 1D array of shape (6,).
        The first 3 elements represent the **rotation vector** :math:`\vec{r_{vec}} = (r_x, r_y, r_z)`.
        The last 3 elements represent the **translation vector** :math:`\vec{t_{vec}} = (t_x, t_y, t_z)`.


    Constants
    ---------
    This model has **0 constants**.


    Jacobians
    ---------
    The following convenient aliases are provided in the transformation result:

    - ``jacobian_dr``: Jacobian of normalized points with respect to the rotation vector. Shape (..., 2, 3).
    - ``jacobian_dt``: Jacobian of normalized points with respect to the translation vector. Shape (..., 2, 3).


    Notes
    -----
    - The transformation is fully characterized by **6 parameters** (rotation + translation).
    - Normalized points are always 2D, obtained after dividing by depth.
    """

    __slots__ = ["_rvec", "_tvec"]

    _n_params: ClassVar[int] = 6
    _n_constants: ClassVar[int] = 0

    def __init__(
        self,
        parameters: Optional[ArrayLike] = None,
        constants: Optional[None] = None,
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

    def _get_jacobian_shorthands(self) -> Dict[str, Tuple[int, int, Optional[str]]]:
        r"""
        Short-hand notation for the Jacobian matrices with respect to the extrinsic parameters.

        - ``dr``: The Jacobian of the normalized points with respect to the rotation vector. It has shape (..., 2, 3).
        - ``dt``: The Jacobian of the normalized points with respect to the translation vector. It has shape (..., 2, 3).

        Returns
        -------
        Dict[str, Tuple[int, int, Optional[str]]]
            A dictionary where keys are names of the custom Jacobian views and values are tuples containing:

            - start index (int): The starting index of the parameters to include in the custom Jacobian view.
            - end index (int): The ending index of the parameters to include in the custom Jacobian view.
            - doc (Optional[str]): A documentation string for the custom Jacobian view.
        """
        return {
            "dr": (0, 3, "Jacobian with respect to the rotation vector (rvec)"),
            "dt": (3, 6, "Jacobian with respect to the translation vector (tvec)"),
        }

    @property
    def parameters(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] the parameters of the extrinsic transformation.

        The parameters are a numpy array of shape (6,) representing the rotation vector and translation vector concatenated.

        .. seealso::

            - :meth:`pycvcam.Cv2Extrinsic.rotation_vector` or ``rvec`` to set the rotation vector of the extrinsic transformation.
            - :meth:`pycvcam.Cv2Extrinsic.translation_vector` or ``tvec`` to set the translation vector of the extrinsic transformation.

        Parameters
        ----------
        parameters : Optional[ArrayLike]
            The extrinsic parameters as a 1D array of shape (6,).
            The first 3 elements represent the rotation vector, and the last 3 elements represent the translation vector.
            If set to None, both rotation and translation vectors will be set to None.

        Returns
        -------
        Optional[numpy.ndarray]
            The parameters of the extrinsic transformation. Shape (6,) or None if not set.
        """
        if self._rvec is None or self._tvec is None:
            return None
        return numpy.concatenate((self._rvec, self._tvec), axis=0)

    @parameters.setter
    def parameters(self, value: Optional[ArrayLike]) -> None:
        if value is None:
            self._rvec = None
            self._tvec = None
            return
        value = numpy.asarray(value, dtype=numpy.float64).flatten()
        if value.shape != (6,):
            raise ValueError("Parameters must be a 1D array of shape (6,).")
        if not numpy.isfinite(value).all():
            raise ValueError("Parameters must be a finite 1D array of shape (6,).")
        self._rvec = value[:3]
        self._tvec = value[3:]

    @property
    def parameter_names(self) -> List[str]:
        r"""
        [Get] the names of the parameters of the extrinsic transformation : ["r_x", "r_y", "r_z", "t_x", "t_y", "t_z"]

        Returns
        -------
        List[str]
            The names of the parameters of the extrinsic transformation.
        """
        return ["r_x", "r_y", "r_z", "t_x", "t_y", "t_z"]

    # =============================================
    # translation vector
    # =============================================
    @property
    def translation_vector(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] the translation vector ``tvec`` of the extrinsic transformation.

        The translation vector is a numpy array of shape (3,) representing the translation of the camera in the world coordinate system.

        .. note::

            An alias for ``translation_vector`` is ``tvec``.

        .. seealso::

            - :meth:`pycvcam.Cv2Extrinsic.rotation_vector` or ``rvec`` to set the rotation vector of the extrinsic transformation.

        Parameters
        ----------
        tvec : Optional[ArrayLike]
            The translation vector of the camera in the world coordinate system. It should be a 1D array of shape (3,).
            If set to None, the translation vector will be set to None.

        Returns
        -------
        Optional[numpy.ndarray]
            The translation vector of the camera in the world coordinate system. (or None if not set)
        """
        return self._tvec

    @translation_vector.setter
    def translation_vector(self, tvec: Optional[ArrayLike]) -> None:
        if tvec is None:
            self._tvec = None
            return
        tvec = numpy.asarray(tvec, dtype=numpy.float64).flatten()
        if tvec.shape != (3,):
            raise ValueError("Translation vector must be a 3D vector.")
        if not numpy.isfinite(tvec).all():
            raise ValueError("Translation vector must be a finite 3D vector.")
        self._tvec = tvec

    @property
    def tvec(self) -> Optional[numpy.ndarray]:
        return self.translation_vector

    @tvec.setter
    def tvec(self, tvec: Optional[ArrayLike]) -> None:
        self.translation_vector = tvec

    # =============================================
    # rotation vector
    # =============================================
    @property
    def rotation_vector(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] the rotation vector ``rvec`` of the extrinsic transformation.

        The rotation vector is a numpy array of shape (3,) representing the rotation of the camera in the world coordinate system.

        .. note::

            An alias for ``rotation_vector`` is ``rvec``.

        .. seealso::

            - :meth:`pycvcam.Cv2Extrinsic.translation_vector` or ``tvec`` to set the translation vector of the extrinsic transformation.

        Parameters
        ----------
        rvec : Optional[ArrayLike]
            The rotation vector of the camera in the world coordinate system. It should be a 1D array of shape (3,).
            If set to None, the rotation vector will be set to None.

        Returns
        -------
        Optional[numpy.ndarray]
            The rotation vector of the camera in the world coordinate system. (or None if not set)
        """
        return self._rvec

    @rotation_vector.setter
    def rotation_vector(self, rvec: Optional[ArrayLike]) -> None:
        if rvec is None:
            self._rvec = None
            return
        rvec = numpy.asarray(rvec, dtype=numpy.float64).flatten()
        if rvec.shape != (3,):
            raise ValueError("Rotation vector must be a 3D vector.")
        if not numpy.isfinite(rvec).all():
            raise ValueError("Rotation vector must be a finite 3D vector.")
        self._rvec = rvec

    @property
    def rvec(self) -> Optional[numpy.ndarray]:
        return self.rotation_vector

    @rvec.setter
    def rvec(self, rvec: Optional[ArrayLike]) -> None:
        self.rotation_vector = rvec

    # =============================================
    # Rotation matrix
    # =============================================
    @property
    def rotation_matrix(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] the rotation matrix of the extrinsic transformation.

        The rotation matrix is a numpy array of shape (3, 3) representing the rotation of the camera in the world coordinate system.

        .. note::

            The rotation matrix is computed using the Rodrigues formula.
            An alias for ``rotation_matrix`` is ``rmat``.

        Parameters
        ----------
        rmat : Optional[ArrayLike]
            The rotation matrix of the camera in the world coordinate system. It should be a 3x3 array.
            If set to None, the rotation vector will be set to None.

        Returns
        -------
        Optional[numpy.ndarray]
            The rotation matrix of the camera in the world coordinate system. (or None if not set)
        """
        if self._rvec is None:
            return None
        return cv2.Rodrigues(self._rvec)[0]

    @rotation_matrix.setter
    def rotation_matrix(self, rmat: Optional[ArrayLike]) -> None:
        if rmat is None:
            self._rvec = None
            return
        rmat = numpy.asarray(rmat, dtype=numpy.float64)
        if rmat.shape != (3, 3):
            raise ValueError("Rotation matrix must be a 3x3 matrix.")
        if not numpy.isfinite(rmat).all():
            raise ValueError("Rotation matrix must be a finite 3x3 matrix.")
        self._rvec = cv2.Rodrigues(rmat)[0].flatten()

    @property
    def rmat(self) -> Optional[numpy.ndarray]:
        return self.rotation_matrix

    @rmat.setter
    def rmat(self, rmat: Optional[ArrayLike]) -> None:
        self.rotation_matrix = rmat

    # ===========================================
    # Transformation matrix
    # ===========================================
    @property
    def transformation_matrix(self) -> Optional[numpy.ndarray]:
        r"""
        [Get/Set] the 4x4 transformation matrix of the extrinsic transformation.

        The transformation matrix is a numpy array of shape (4, 4) representing the rotation and translation of the camera in the world coordinate system.

        .. math::
        
            \begin{bmatrix}
            R & T \\
            0 & 1
            \end{bmatrix}
            
        .. note::
        
            An alias for ``transformation_matrix`` is ``tmatrix``.
            
        Parameters
        ----------
        tmatrix : Optional[ArrayLike]
            The 4x4 transformation matrix of the camera in the world coordinate system. It should be a 4x4 array.
            If set to None, the rotation and translation vectors will be set to None.

        Returns
        -------
        Optional[numpy.ndarray]
            The 4x4 transformation matrix of the camera in the world coordinate system. (or None if not set)
        """
        if self._rvec is None or self._tvec is None:
            return None
        rmat = cv2.Rodrigues(self._rvec)[0]
        transformation_matrix = numpy.eye(4, dtype=numpy.float64)
        transformation_matrix[:3, :3] = rmat
        transformation_matrix[:3, 3] = self._tvec
        return transformation_matrix

    @transformation_matrix.setter
    def transformation_matrix(self, tmatrix: Optional[ArrayLike]) -> None:
        if tmatrix is None:
            self._rvec = None
            self._tvec = None
            return
        tmatrix = numpy.asarray(tmatrix, dtype=numpy.float64)
        if tmatrix.shape != (4, 4):
            raise ValueError("Transformation matrix must be a 4x4 matrix.")
        if not numpy.isfinite(tmatrix).all():
            raise ValueError("Transformation matrix must be a finite 4x4 matrix.")
        rmat = tmatrix[:3, :3]
        tvec = tmatrix[:3, 3]
        self.rotation_matrix = rmat
        self.translation_vector = tvec

    @property
    def tmatrix(self) -> Optional[numpy.ndarray]:
        return self.transformation_matrix

    @tmatrix.setter
    def tmatrix(self, tmatrix: Optional[ArrayLike]) -> None:
        self.transformation_matrix = tmatrix

    # =============================================
    # Frame (from py3dframe)
    # =============================================
    @property
    def frame(self) -> Optional[Frame]:
        r"""
        [Get/Set] the 3D frame of the extrinsic transformation.

        The frame is a py3dframe.Frame object representing the 3D frame of the camera in the world coordinate system.

        .. seealso::

            https://github.com/Artezaru/py3dframe for more information about the Frame class.

        Returns
        -------
        Optional[Frame]
            The 3D frame of the camera in the world coordinate system. (or None if not set)
        """
        if self._rvec is None or self._tvec is None:
            return None
        return Frame.from_rotation_vector(
            translation=self._tvec, rotation_vector=self._rvec, convention=4
        )

    @frame.setter
    def frame(self, frame: Optional[Frame]) -> None:
        if frame is None:
            self._rvec = None
            self._tvec = None
            return
        if not isinstance(frame, Frame):
            raise ValueError("Frame must be a py3dframe.Frame object.")
        self._rvec = frame.get_global_rotation_vector(convention=4).flatten()
        self._tvec = frame.get_global_translation(convention=4).flatten()

    # =============================================
    # Instantiation methods
    # =============================================
    @classmethod
    def from_rt(cls, rvec: ArrayLike, tvec: ArrayLike) -> Cv2Extrinsic:
        r"""
        Class method to create a Cv2Extrinsic object from a rotation vector and a translation vector.

        Parameters
        ----------
        rvec : ArrayLike
            The rotation vector of the camera in the world coordinate system. It should be an array-like object of shape (3,).

        tvec : ArrayLike
            The translation vector of the camera in the world coordinate system. It should be an array-like object of shape (3,).

        Returns
        -------
        Cv2Extrinsic
            A new instance of the Cv2Extrinsic class with the specified rotation and translation vectors.


        Examples
        --------
        Create an extrinsic object with a rotation vector and a translation vector:

        .. code-block:: python

            import numpy as np

            from pycvcam import Cv2Extrinsic

            rvec = numpy.array([0.1, 0.2, 0.3])
            tvec = numpy.array([0.5, 0.5, 0.5])

            extrinsic = Cv2Extrinsic.from_rt(rvec, tvec)

        """
        extrinsic = cls()
        extrinsic.rotation_vector = rvec
        extrinsic.translation_vector = tvec
        return extrinsic

    @classmethod
    def from_frame(cls, frame: Frame) -> Cv2Extrinsic:
        r"""
        Class method to create a Cv2Extrinsic object from a 3D frame.

        Parameters
        ----------
        frame : Frame
            The 3D frame of the camera in the world coordinate system. It should be a py3dframe.Frame object.

        Returns
        -------
        Cv2Extrinsic
            A new instance of the Cv2Extrinsic class with the specified 3D frame.


        Examples
        --------
        Create an extrinsic object with a 3D frame:

        .. code-block:: python

            from py3dframe import Frame
            from pycvcam import Cv2Extrinsic

            frame = Frame(translation=[0.5, 0.5, 0.5], rotation_vector=[0.1, 0.2, 0.3], convention=4)
            extrinsic = Cv2Extrinsic.from_frame(frame)

        """
        extrinsic = cls()
        extrinsic.frame = frame
        return extrinsic

    @classmethod
    def from_tmatrix(cls, tmatrix: ArrayLike) -> Cv2Extrinsic:
        r"""
        Class method to create a Cv2Extrinsic object from a 4x4 transformation matrix.

        Parameters
        ----------
        tmatrix : ArrayLike
            The 4x4 transformation matrix of the camera in the world coordinate system. It should be an array-like object of shape (4, 4).

        Returns
        -------
        Cv2Extrinsic
            A new instance of the Cv2Extrinsic class with the specified transformation matrix.


        Examples
        --------
        Create an extrinsic object with a transformation matrix:

        .. code-block:: python

            import numpy as np

            from pycvcam import Cv2Extrinsic

            tmatrix = numpy.array([[0.93629336, -0.27509585, 0.21835066, 0.5],
                                   [0.28962948, 0.95642509, -0.03695701, 0.5],
                                   [-0.19866933, 0.0978434, 0.97517033, 0.5],
                                   [0.0, 0.0, 0.0, 1.0]])

            extrinsic = Cv2Extrinsic.from_tmatrix(tmatrix)

        """
        extrinsic = cls()
        extrinsic.transformation_matrix = tmatrix
        return extrinsic

    # =============================================
    # Transform methods
    # =============================================
    def _transform(
        self, world_points: numpy.ndarray, *, dx: bool = False, dp: bool = False
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Compute the transformation from 3D **world points** to 2D **normalized camera points**.

        The transformation consists of a change of reference frame followed by perspective normalization:

        1. **Transform world to camera coordinates**:

        .. math::

            \vec{X}_c = R \cdot \vec{X}_w + T

        2. **Normalize camera coordinates**:

        .. math::

            \vec{x}_n = \frac{1}{Z_c} \cdot \vec{X}_c

        where:

        - :math:`\vec{X}_w` : 3D point in the world coordinate system.
        - :math:`\vec{X}_c` : 3D point in the camera coordinate system.
        - :math:`R` : 3×3 rotation matrix.
        - :math:`T` : 3×1 translation vector.
        - :math:`Z_c` : depth of the point in camera coordinates.
        - :math:`\vec{x}_n` : normalized 2D point in the camera plane.

        .. warning::

            This method is intended to be used internally by
            :meth:`pycvcam.Transform.transform`. Ensure `world_points` has
            shape `(n_points, 3)` before calling.


        Parameters
        ----------
        world_points : numpy.ndarray
            Input 3D points in world coordinates. Shape `(n_points, 3)`.

        dx : bool, optional
            If True, compute the Jacobian with respect to the input 3D points.
            Default is False.

        dp : bool, optional
            If True, compute the Jacobian with respect to the extrinsic parameters.
            Default is False.


        Returns
        -------
        normalized_points : numpy.ndarray
            The normalized points in camera coordinates. Shape `(n_points, 2)`.

        jacobian_dx : Optional[numpy.ndarray]
            Jacobian of normalized points with respect to world points. Shape `(n_points, 2, 3)` if `dx` is True, else None.

        jacobian_dp : Optional[numpy.ndarray]
            Jacobian of normalized points with respect to extrinsic parameters. Shape `(n_points, 2, 6)` if `dp` is True, else None.


        Jacobians
        ---------
        - **dx**: Jacobian of normalized points with respect to world points. Shape `(n_points, 2, 3)`.
        - **dp**: Jacobian of normalized points with respect to extrinsic parameters
          (rotation vector + translation vector). Shape `(n_points, 2, 6)`.

        """
        # Get the number of points
        n_points = world_points.shape[0]

        # Get the rotation matrix and translation vector
        rmat, jacobian = cv2.Rodrigues(self._rvec)
        rmat = numpy.asarray(rmat, dtype=numpy.float64)  # shape (3, 3)
        jacobian = numpy.asarray(
            jacobian, dtype=numpy.float64
        )  # shape (3, 9) [R11,R12,R13,R21,R22,R23,R31,R32,R33]
        rmat_dr = jacobian.reshape(3, 3, 3).transpose(
            1, 2, 0
        )  # shape (3, 3, 3) # [i, j, k] = dR[i,j]/drvec[k]

        # ==================
        # Camera points
        # ==================
        # Compute the camera points
        points_camera_flat = (
            world_points @ rmat.T + self._tvec[numpy.newaxis, :]
        )  # shape (n_points, 3)
        X_C = points_camera_flat[:, 0]  # shape (n_points,)
        Y_C = points_camera_flat[:, 1]  # shape (n_points,)
        Z_C = points_camera_flat[:, 2]  # shape (n_points,)

        # Compute the jacobian with respect to the world points
        if dx:
            points_camera_flat_dx = numpy.broadcast_to(rmat, (n_points, 3, 3))
            X_C_dx = points_camera_flat_dx[:, 0, :]  # shape (n_points, 3)
            Y_C_dx = points_camera_flat_dx[:, 1, :]  # shape (n_points, 3)
            Z_C_dx = points_camera_flat_dx[:, 2, :]  # shape (n_points, 3)

        # Compute the jacobian with respect to the extrinsic parameters
        if dp:
            points_camera_flat_dp = numpy.empty(
                (n_points, 3, 6), dtype=numpy.float64
            )  # shape (n_points, 3, 6)
            for k in range(3):
                points_camera_flat_dp[:, :, k] = (
                    world_points @ rmat_dr[:, :, k].T
                )  # shape (n_points, 3)
            points_camera_flat_dp[:, :, 3] = numpy.array(
                [1.0, 0.0, 0.0], dtype=numpy.float64
            )[
                numpy.newaxis, :
            ]  # shape (n_points, 3)
            points_camera_flat_dp[:, :, 4] = numpy.array(
                [0.0, 1.0, 0.0], dtype=numpy.float64
            )[
                numpy.newaxis, :
            ]  # shape (n_points, 3)
            points_camera_flat_dp[:, :, 5] = numpy.array(
                [0.0, 0.0, 1.0], dtype=numpy.float64
            )[
                numpy.newaxis, :
            ]  # shape (n_points, 3)
            X_C_dp = points_camera_flat_dp[:, 0, :]  # shape (n_points, 6)
            Y_C_dp = points_camera_flat_dp[:, 1, :]  # shape (n_points, 6)
            Z_C_dp = points_camera_flat_dp[:, 2, :]  # shape (n_points, 6)

        # ==================
        # Normalized points
        # ==================
        if numpy.any(numpy.abs(points_camera_flat[:, 2]) < 1e-6):
            raise ValueError(
                "The Z coordinate of the camera points is too close to zero. This may cause numerical instability."
            )

        # Compute the normalized points
        iZ_C = 1.0 / Z_C  # shape (n_points,)

        normalized_points_flat = numpy.empty(
            (n_points, 2), dtype=numpy.float64
        )  # shape (n_points, 2)
        x_N = X_C * iZ_C
        y_N = Y_C * iZ_C
        normalized_points_flat[:, 0] = x_N
        normalized_points_flat[:, 1] = y_N

        # Compute the jacobian with respect to the camera points
        if dx:
            jacobian_flat_dx = numpy.empty(
                (n_points, 2, 3), dtype=numpy.float64
            )  # shape (n_points, 2, 3)
            jacobian_flat_dx[:, 0, :] = (
                X_C_dx - x_N[:, numpy.newaxis] * Z_C_dx
            ) * iZ_C[
                :, numpy.newaxis
            ]  # shape (n_points, 3)
            jacobian_flat_dx[:, 1, :] = (
                Y_C_dx - y_N[:, numpy.newaxis] * Z_C_dx
            ) * iZ_C[
                :, numpy.newaxis
            ]  # shape (n_points, 3)

        # Compute the jacobian with respect to the extrinsic parameters
        if dp:
            jacobian_flat_dp = numpy.empty(
                (n_points, 2, 6), dtype=numpy.float64
            )  # shape (n_points, 2, 6)
            jacobian_flat_dp[:, 0, :] = (
                X_C_dp - x_N[:, numpy.newaxis] * Z_C_dp
            ) * iZ_C[
                :, numpy.newaxis
            ]  # shape (n_points, 6)
            jacobian_flat_dp[:, 1, :] = (
                Y_C_dp - y_N[:, numpy.newaxis] * Z_C_dp
            ) * iZ_C[
                :, numpy.newaxis
            ]  # shape (n_points, 6)

        if not dx:
            jacobian_flat_dx = None
        if not dp:
            jacobian_flat_dp = None

        return normalized_points_flat, jacobian_flat_dx, jacobian_flat_dp

    def _inverse_transform(
        self,
        normalized_points: numpy.ndarray,
        *,
        dx: bool = False,
        dp: bool = False,
        depth: Optional[numpy.ndarray] = None,
    ) -> Tuple[numpy.ndarray, Optional[numpy.ndarray], Optional[numpy.ndarray]]:
        r"""
        Compute the inverse transformation from 2D **normalized camera points** to 3D **world points**.

        The inverse transformation consists of un-normalizing the points in the camera
        coordinate system and then applying the inverse extrinsic transformation:

        1. **Un-normalize points in camera coordinates**:

        .. math::

            \vec{X}_c = \vec{x}_n \cdot Z_c

        2. **Transform camera coordinates to world coordinates**:

        .. math::

            \vec{X}_w = R^{-1} \cdot (\vec{X}_c - T)

        where:

        - :math:`\vec{x}_n` : normalized 2D point in the camera plane.
        - :math:`Z_c` : depth of the point in camera coordinates. If not provided, assumed 1.0.
        - :math:`\vec{X}_c` : 3D point in camera coordinates.
        - :math:`\vec{X}_w` : 3D point in world coordinates.
        - :math:`R` : 3×3 rotation matrix.
        - :math:`T` : 3×1 translation vector.


        .. warning::

            This method is intended to be used internally by
            :meth:`pycvcam.Transform.inverse_transform`. Ensure `normalized_points`
            has shape `(n_points, 2)` and `depth` (if provided) matches the number of points.


        Parameters
        ----------
        normalized_points : numpy.ndarray
            Input 2D normalized points in camera coordinates. Shape `(n_points, 2)`.

        dx : bool, optional
            If True, compute the Jacobian with respect to normalized points.
            Default is False.

        dp : bool, optional
            If True, compute the Jacobian with respect to extrinsic parameters.
            Default is False.

        depth : Optional[numpy.ndarray], optional
            Depth of each point in camera coordinates. If None, all depths are assumed to be 1.0.
            Shape should match the number of points in `normalized_points`.


        Returns
        -------
        world_points : numpy.ndarray
            3D points in world coordinates. Shape `(n_points, 3)`.

        jacobian_dx : Optional[numpy.ndarray]
            Jacobian of world points with respect to normalized points. Shape `(n_points, 3, 2)` if `dx` is True, else None.

        jacobian_dp : Optional[numpy.ndarray]
            Jacobian of world points with respect to extrinsic parameters. Shape `(n_points, 3, 6)` if `dp` is True, else None.


        Jacobians
        ---------
        - **dx**: Jacobian of world points with respect to normalized points. Shape `(n_points, 3, 2)`.
        - **dp**: Jacobian of world points with respect to extrinsic parameters
          (rotation vector + translation vector). Shape `(n_points, 3, 6)`.


        """
        # Get the number of points
        n_points = normalized_points.shape[0]

        # Get the rotation matrix and translation vector
        rmat, jacobian = cv2.Rodrigues(self._rvec)
        rmat = numpy.asarray(rmat, dtype=numpy.float64)  # shape (3, 3)
        rmat_inv = rmat.T  # Inverse of the rotation matrix (R^{-1} = R^{T})
        jacobian = numpy.asarray(
            jacobian, dtype=numpy.float64
        )  # shape (3, 9) [R11,R12,R13,R21,R22,R23,R31,R32,R33]
        rmat_dr = jacobian.reshape(3, 3, 3).transpose(
            1, 2, 0
        )  # shape (3, 3, 3) # [i, j, k] = dR[i,j]/drvec[k]
        rmat_inv_dr = rmat_dr.transpose(
            1, 0, 2
        )  # shape (3, 3, 3) # [i, j, k] = dR^{-1}[i,j]/drvec[k] = dR^{T}[i,j]/drvec[k] = dR[j,i]/drvec[k]

        # ==================
        # Check depth
        # ==================
        if depth is None:
            depth = numpy.ones((n_points,), dtype=numpy.float64)
        else:
            depth = numpy.asarray(depth, dtype=numpy.float64).flatten()
            if depth.shape != (n_points,):
                raise ValueError(
                    "Depth must be a 1D array with the same number of points as normalized_points."
                )

        # ==================
        # Camera points
        # ==================
        # Compute the camera points
        X_C = normalized_points[:, 0] * depth  # shape (n_points,)
        Y_C = normalized_points[:, 1] * depth  # shape (n_points,)
        Z_C = depth  # shape (n_points,)

        points_camera_flat = numpy.empty(
            (n_points, 3), dtype=numpy.float64
        )  # shape (n_points, 3)
        points_camera_flat[:, 0] = X_C
        points_camera_flat[:, 1] = Y_C
        points_camera_flat[:, 2] = Z_C

        # Compute the jacobian with respect to the normalized points
        if dx:
            points_camera_flat_dx = numpy.empty(
                (n_points, 3, 2), dtype=numpy.float64
            )  # shape (n_points, 3, 2)
            points_camera_flat_dx[:, 0, 0] = depth  # shape (n_points, 2)
            points_camera_flat_dx[:, 0, 1] = 0.0
            points_camera_flat_dx[:, 1, 0] = 0.0
            points_camera_flat_dx[:, 1, 1] = depth  # shape (n_points, 2)
            points_camera_flat_dx[:, 2, 0] = 0.0
            points_camera_flat_dx[:, 2, 1] = 0.0

        # ===================
        # World points
        # ===================
        # Compute the world points
        world_points_flat = (
            points_camera_flat - self._tvec[numpy.newaxis, :]
        ) @ rmat_inv.T  # shape (n_points, 3)

        # Compute the jacobian with respect to the camera points
        if dx:
            world_points_flat_dx = numpy.empty(
                (n_points, 3, 2), dtype=numpy.float64
            )  # shape (n_points, 3, 2)
            world_points_flat_dx[:, :, 0] = (
                points_camera_flat_dx[:, :, 0] @ rmat_inv.T
            )  # shape (n_points, 3)
            world_points_flat_dx[:, :, 1] = (
                points_camera_flat_dx[:, :, 1] @ rmat_inv.T
            )  # shape (n_points, 3)

        # Compute the jacobian with respect to the extrinsic parameters
        if dp:
            world_points_flat_dp = numpy.empty(
                (n_points, 3, 6), dtype=numpy.float64
            )  # shape (n_points, 3, 6)
            for k in range(3):
                world_points_flat_dp[:, :, k] = (
                    points_camera_flat - self._tvec[numpy.newaxis, :]
                ) @ rmat_inv_dr[:, :, k].T
            world_points_flat_dp[:, :, 3] = (
                -numpy.array([1.0, 0.0, 0.0], dtype=numpy.float64)[numpy.newaxis, :]
                @ rmat_inv.T
            )
            world_points_flat_dp[:, :, 4] = (
                -numpy.array([0.0, 1.0, 0.0], dtype=numpy.float64)[numpy.newaxis, :]
                @ rmat_inv.T
            )
            world_points_flat_dp[:, :, 5] = (
                -numpy.array([0.0, 0.0, 1.0], dtype=numpy.float64)[numpy.newaxis, :]
                @ rmat_inv.T
            )

        if not dx:
            world_points_flat_dx = None
        if not dp:
            world_points_flat_dp = None

        return world_points_flat, world_points_flat_dx, world_points_flat_dp

    def _compute_rays(self, normalized_points: numpy.ndarray) -> numpy.ndarray:
        r"""
        Compute the 3D rays from the camera to the scene in world coordinates.

        Each ray consists of:

        - The **origin**: the 3D position of the point in world coordinates.
        - The **direction**: a unit vector pointing from the camera center to the point in world coordinates.

        Let:

        - :math:`\vec{X}_n` be the 3D normalized points in camera coordinates with coordinates `(x_n, y_n, 1.0)`.
        - :math:`\vec{O}` be the camera center at `(0, 0, 0)` in camera coordinates.
        - :math:`R` be the rotation matrix of the extrinsic transformation.
        - :math:`T` be the translation vector of the extrinsic transformation.

        Then the transformation to world coordinates is:

        .. math::

            \vec{X}_w = R^{-1} \cdot (\vec{X}_n - T)

            \vec{O}_w = - R^{-1} \cdot T

        The ray origin is :math:`\vec{X}_w` and the ray direction is:

        .. math::

            \vec{d}_w = \frac{\vec{X}_w - \vec{O}_w}{\|\vec{X}_w - \vec{O}_w\|}

        This ensures that each ray starts at the world position of the point and points outward from the camera.

        Parameters
        ----------
        normalized_points : numpy.ndarray
            Input 2D normalized points in camera coordinates. Shape `(n_points, 2)`.

        Returns
        -------
        numpy.ndarray
            Rays in world coordinates. Shape `(n_points, 6)`, where the first three elements
            of each row are the origin `(x, y, z)` and the last three elements are the
            normalized direction `(dx, dy, dz)`.
        """
        # Get the number of points
        n_points = normalized_points.shape[0]

        # Get the rotation matrix and translation vector
        rmat, _ = cv2.Rodrigues(self._rvec)
        rmat_inv = rmat.T
        tvec = self._tvec

        # Compute the origin of the ray in the world coordinate system
        origin_world = (-tvec[numpy.newaxis, :] @ rmat_inv.T).flatten()  # shape (3,)

        # Compute the normalized points in the world coordinate system
        normalized_points_world = (
            numpy.concatenate(
                (normalized_points, numpy.ones((n_points, 1), dtype=numpy.float64)),
                axis=1,
            )
            - tvec[numpy.newaxis, :]
        ) @ rmat_inv.T  # shape (n_points, 3)

        # Compute the direction of the ray in the world coordinate system
        direction_world = (
            normalized_points_world - origin_world[numpy.newaxis, :]
        )  # shape (n_points, 3)

        # Create the rays in the world coordinate system
        rays = numpy.empty((n_points, 6), dtype=numpy.float64)  # shape (n_points, 6)
        rays[:, :3] = (
            normalized_points_world  # The first 3 elements are the origin of the ray in the world coordinate system
        )
        rays[:, 3:] = (
            direction_world
            / numpy.linalg.norm(direction_world, axis=1)[:, numpy.newaxis]
        )  # The last 3 elements are the direction of the ray in the world coordinate system

        return rays
