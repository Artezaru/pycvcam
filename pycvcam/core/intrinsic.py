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

from typing import ClassVar, List, Tuple, Optional
import numpy
from numpy.typing import ArrayLike

from .transform import Transform, TransformResult


class Intrinsic(Transform):
    r"""
    Abstract base class for intrinsic camera transformations.

    This class represents the **intrinsic transformation**, which is typically the
    last step in the camera projection pipeline:

        world_points → normalized_points → distorted_points → image_points

    The purpose of an intrinsic transformation is to map **distorted normalized
    coordinates** to **image coordinates** in the image plane.

    This abstract class defines the interface for all intrinsic transformations
    and provides common properties and aliases for convenience.

    Attributes & Aliases
    --------------------
    - ``input_dim`` : int
        The input dimension of the transformation. Always 2 (x, y).

    - ``output_dim`` : int
        The output dimension of the transformation. Always 2 (x, y).

    - ``image_points`` / ``x_i`` :
        Alias for the forward transformation result (from distorted points to
        image coordinates).

    - ``distorted_points`` / ``x_d`` :
        Alias for the inverse transformation result (from image points back to
        distorted normalized coordinates).

    Notes
    -----
    - If the camera does **not** have distortion, the ``distorted_points`` are
      identical to the ``normalized_points``.
    - The methods ``scale`` and ``unscale`` are provided as convenient aliases
      for ``transform`` and ``inverse_transform``, respectively.
    - Subclasses must implement ``_transform`` and ``_inverse_transform`` to
      define the actual mapping and, optionally, the Jacobians.

    """

    _input_dim: ClassVar[int] = 2
    _output_dim: ClassVar[int] = 2

    # =============================================
    # Properties
    # =============================================
    @property
    def input_dim(self) -> int:
        r"""
        The input dimension of the transformation, which is 2 for the intrinsic transformation.

        Returns
        -------
        int
            The input dimension of the transformation.

        """
        return self._input_dim

    @property
    def output_dim(self) -> int:
        r"""
        The output dimension of the transformation, which is 2 for the intrinsic transformation.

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

        - ``image_points`` and ``x_i`` are added.

        Returns
        -------
        List[str]
            A list of aliases for the transformed points.

        """
        return ["image_points", "x_i"]

    def _get_inverse_transform_aliases(self) -> List[str]:
        r"""
        Property to return a list of aliases for the inverse transformed points.

        - ``distorted_points`` and ``x_d`` are added.

        Returns
        -------
        List[str]
            A list of aliases for the inverse transformed points.

        """
        return ["distorted_points", "x_d"]

    def scale(
        self,
        distorted_points: ArrayLike,
        *,
        transpose: bool = False,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> TransformResult:
        r"""
        Alias for the ``transform`` method, which applies the intrinsic transformation to the points.

        .. seealso::

            - :meth:`pycvcam.Transform.transform` for applying the transformation to points.

        """
        return self.transform(
            distorted_points, transpose=transpose, dx=dx, dp=dp, **kwargs
        )

    def unscale(
        self,
        image_points: ArrayLike,
        *,
        transpose: bool = False,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> TransformResult:
        r"""
        Alias for the ``inverse_transform`` method, which applies the inverse intrinsic transformation to the points.

        .. seealso::

            - :meth:`pycvcam.Transform.inverse_transform` for applying the inverse transformation to points.

        """
        return self.inverse_transform(
            image_points, transpose=transpose, dx=dx, dp=dp, **kwargs
        )
