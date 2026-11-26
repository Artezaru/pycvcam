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

from typing import ClassVar, List, Tuple
from abc import abstractmethod
import numpy
from numpy.typing import ArrayLike

from .transform import Transform, TransformResult
from .rays import Rays


class Extrinsic(Transform):
    r"""
    Abstract base class for extrinsic camera transformations.

    This class represents the **extrinsic transformation**, which is typically the
    first step in the camera projection pipeline:

        world_points → normalized_points → distorted_points → image_points

    The purpose of an extrinsic transformation is to map **world coordinates**
    to **normalized camera coordinates** in the camera frame.

    Attributes & Aliases
    ---------------------
    - ``input_dim`` : int
        The input dimension of the transformation. Always 3 (X, Y, Z).

    - ``output_dim`` : int
        The output dimension of the transformation. Always 2 (x, y).

    - ``normalized_points`` / ``x_n`` :
        Alias for the forward transformation result (from world points to
        normalized camera coordinates).

    - ``world_points`` / ``x_w`` :
        Alias for the inverse transformation result (from normalized points
        back to world coordinates).

    Notes
    -----
    - The methods ``project`` and ``unproject`` are provided as convenient aliases
      for ``transform`` and ``inverse_transform``, respectively.
    - The extrinsic transformation also implements a method ``compute_rays``
      to compute rays originating from the camera passing through the world points,
      useful for ray tracing and related applications.
    - Subclasses must implement ``_transform``, ``_inverse_transform``, and
      ``_compute_rays`` to define the actual mappings and ray computations.
    """

    _input_dim: ClassVar[int] = 3
    _output_dim: ClassVar[int] = 2

    # =============================================
    # Properties
    # =============================================
    @property
    def input_dim(self) -> int:
        r"""
        The input dimension of the transformation, which is 3 for the extrinsic transformation.

        Returns
        -------
        int
            The input dimension of the transformation.

        """
        return self._input_dim

    @property
    def output_dim(self) -> int:
        r"""
        The output dimension of the transformation, which is 2 for the extrinsic transformation.

        Returns
        -------
        int
            The output dimension of the transformation.

        """
        return self._output_dim

    # =============================================
    # Adding aliases for the transformation
    # =============================================
    def _get_transform_aliases(self) -> List[str]:
        r"""
        Property to return a list of aliases for the transformed points.

        - ``normalized_points`` and ``x_n`` for the result of the transformation.

        Returns
        -------
        List[str]
            A list of aliases for the transformed points.
        """
        return ["normalized_points", "x_n"]

    def _get_inverse_transform_aliases(self) -> List[str]:
        r"""
        Property to return a list of aliases for the inverse transformed points.

        - ``world_points`` and ``x_w`` are added.

        Returns
        -------
        List[str]
            A list of aliases for the inverse transformed points.
        """
        return ["world_points", "x_w"]

    def project(
        self,
        world_points: ArrayLike,
        *,
        transpose: bool = False,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> TransformResult:
        r"""
        Alias for the ``transform`` method, which applies the extrinsic transformation to the points.

        .. seealso::

            - :meth:`pycvcam.Transform.transform` for applying the transformation to points.

        """
        return self.transform(world_points, transpose=transpose, dx=dx, dp=dp, **kwargs)

    def unproject(
        self,
        normalized_points: ArrayLike,
        *,
        transpose: bool = False,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> TransformResult:
        r"""
        Alias for the ``inverse_transform`` method, which applies the inverse extrinsic transformation to the points.

        .. seealso::

            - :meth:`pycvcam.Transform.inverse_transform` for applying the inverse transformation to points.

        """
        return self.inverse_transform(
            normalized_points, transpose=transpose, dx=dx, dp=dp, **kwargs
        )

    # =============================================
    # Implementing the rays computation
    # =============================================
    def compute_rays(
        self,
        normalized_points: ArrayLike,
        *,
        transpose: bool = False,
        _skip: bool = False,
        **kwargs,
    ) -> Rays:
        r"""
        Compute rays originating from the camera passing through given normalized points.

        In a camera model, each point in the image corresponds to a ray in 3D space.
        This method computes the rays in world coordinates corresponding to the
        provided **normalized camera coordinates**.

        Each ray is represented by its **origin** (camera center) and **direction**
        in world coordinates. The output is concatenated as a single array with
        the last dimension of size 6: (origin_x, origin_y, origin_z, dir_x, dir_y, dir_z).

        Parameters
        ----------
        normalized_points : ArrayLike
            Normalized points in the camera coordinate system. Shape (..., 2).

        transpose : bool, optional
            If True, the input and output arrays are transposed to shape (2, ...)
            for inputs and (6, ...) for outputs. Default is False.

        _skip : bool, optional
            If True, skip internal checks and transformations for efficiency. Default is False.

        **kwargs : dict
            Additional arguments to be passed to the underlying transformation method.

        Returns
        -------
        :class:`Rays`
            Rays in world coordinates, with shape (..., 6), where the last dimension
            encodes the ray origin and direction.

        Notes
        -----
        - This method relies on the subclass implementation of ``_compute_rays`` to
          define how normalized points map to rays in the world frame.
        - Useful for ray tracing, 3D reconstruction, or geometric computations
          involving camera rays.
        """
        if not _skip:
            # Check the boolean flags
            if not isinstance(transpose, bool):
                raise TypeError(f"transpose must be a boolean, got {type(transpose)}")

            # Check if the transformation is set
            if not self.is_set():
                raise ValueError(
                    "Transformation parameters are not set. Please set the parameters before transforming points."
                )

            # Convert input points to float
            points = numpy.asarray(normalized_points, dtype=numpy.float64)

            # Check the shape of the input points
            if points.ndim < 2:
                raise ValueError(
                    f"Input points must have at least 2 dimensions, got {points.ndim} dimensions."
                )

            # Transpose the input points if requested
            if transpose:
                points = numpy.moveaxis(
                    points, 0, -1
                )  # (output_dim, ...) -> (..., output_dim)

            # Save the shape of the input points
            shape = points.shape  # (..., output_dim)

            # Check the last dimension of the input points
            if shape[-1] != self.output_dim:
                raise ValueError(
                    f"Input points must have {self.output_dim} dimensions, got {shape[-1]} dimensions."
                )

            # Flatten the input points to 2D for processing
            points = points.reshape(-1, self.output_dim)  # (n_points, output_dim)

        # Apply the inverse transformation
        rays = self._compute_rays(points, **kwargs)  # (n_points, 6)

        if not _skip:
            # Reshape the transformed points to the original shape
            rays = rays.reshape(*shape[:-1], 6)  # (n_points, 6) -> (..., 6)

            # Transpose the transformed points if requested
            if transpose:
                rays = numpy.moveaxis(rays, -1, 0)  # (..., 6) -> (6, ...)

        # Return the result as a InverseTransformResult object
        return Rays(rays, transpose=transpose)

    @abstractmethod
    def _compute_rays(
        self, normalized_points: numpy.ndarray, **kwargs
    ) -> numpy.ndarray:
        r"""
        Compute rays in world coordinates for the given normalized camera points.

        Each ray consists of an **origin** and a **direction** in 3D space:

        - The **origin** is the normalized point lifted to 3D by adding z = 1.

        The rays are stored as a concatenated array with shape ``(n_points, 6)``:

            [..., 0:3] → origin (x, y, z)
            [..., 3:6] → direction (dx, dy, dz)

        Parameters
        ----------
        normalized_points : numpy.ndarray
            Camera normalized coordinates. Shape ``(n_points, 2)``.

        Returns
        -------
        numpy.ndarray
            Rays in world coordinates. Shape ``(n_points, 6)``, with each row
            representing [origin_x, origin_y, origin_z, dir_x, dir_y, dir_z].

        Notes
        -----
        - This is an abstract method and must be implemented by subclasses.
        - The default convention assumes the ray direction is along the positive z-axis.
        """
        raise NotImplementedError("This method should be implemented by subclasses.")
