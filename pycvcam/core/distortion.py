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
from numpy.typing import ArrayLike

from .transform import Transform, TransformResult


class Distortion(Transform):
    r"""
    Abstract base class for distortion camera transformations.

    This class represents the **distortion transformation**, which is typically the
    central step in the camera projection pipeline:

        world_points → normalized_points → distorted_points → image_points

    The purpose of a distortion transformation is to map **normalized coordinates**
    to **distorted normalized coordinates**.

    This abstract class defines the interface for all distortion transformations
    and provides common properties and aliases for convenience.

    Attributes & Aliases
    --------------------
    - ``input_dim`` : int
        The input dimension of the transformation. Always 2 (x, y).

    - ``output_dim`` : int
        The output dimension of the transformation. Always 2 (x, y).

    - ``distorted_points`` / ``x_d`` :
        Alias for the forward transformation result (from normalized points to
        distorted normalized coordinates).

    - ``normalized_points`` / ``x_n`` :
        Alias for the inverse transformation result (from distorted normalized points back to
        normalized coordinates).

    Notes
    -----
    - The methods ``distort`` and ``undistort`` are provided as convenient aliases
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
        The input dimension of the transformation, which is 2 for the distortion transformation.

        Returns
        -------
        int
            The input dimension of the transformation.

        """
        return self._input_dim

    @property
    def output_dim(self) -> int:
        r"""
        The output dimension of the transformation, which is 2 for the distortion transformation.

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

        - ``distorted_points`` and ``x_d`` are added.

        Returns
        -------
        List[str]
            A list of aliases for the transformed points.
        """
        return ["distorted_points", "x_d"]

    def _get_inverse_transform_aliases(self) -> List[str]:
        r"""
        Property to return a list of aliases for the inverse transformed points.

        - ``normalized_points`` and ``x_n`` are added.

        Returns
        -------
        List[str]
            A list of aliases for the inverse transformed points.
        """
        return ["normalized_points", "x_n"]

    def distort(
        self,
        normalized_points: ArrayLike,
        *,
        transpose: bool = False,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> TransformResult:
        r"""
        Alias for the ``transform`` method, which applies the distortion transformation to the points.

        .. seealso::

            - :meth:`pycvcam.Transform.transform` for applying the transformation to points.

        """
        return self.transform(
            normalized_points, transpose=transpose, dx=dx, dp=dp, **kwargs
        )

    def undistort(
        self,
        distorted_points: ArrayLike,
        *,
        transpose: bool = False,
        dx: bool = False,
        dp: bool = False,
        **kwargs,
    ) -> TransformResult:
        r"""
        Alias for the ``inverse_transform`` method, which applies the inverse distortion transformation to the points.

        .. seealso::

            - :meth:`pycvcam.Transform.inverse_transform` for applying the inverse transformation to points.

        """
        return self.inverse_transform(
            distorted_points, transpose=transpose, dx=dx, dp=dp, **kwargs
        )
