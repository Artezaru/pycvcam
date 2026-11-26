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

from typing import Optional, Dict
from numpy.typing import ArrayLike
import numpy
import cv2
import scipy

from .core.distortion import Distortion
from .core.intrinsic import Intrinsic
from .core.extrinsic import Extrinsic
from .core.rays import Rays

from .distortion_objects.no_distortion import NoDistortion
from .intrinsic_objects.no_intrinsic import NoIntrinsic
from .extrinsic_objects.no_extrinsic import NoExtrinsic


def compute_rays(
    image_points: ArrayLike,
    intrinsic: Optional[Intrinsic],
    distortion: Optional[Distortion],
    extrinsic: Optional[Extrinsic],
    *,
    transpose: bool = False,
    inverse_intrinsic_kwargs: Optional[Dict] = None,
    inverse_distortion_kwargs: Optional[Dict] = None,
    ray_extrinsic_kwargs: Optional[Dict] = None,
) -> Rays:
    r"""

    Compute the rays emitted from the camera to the scene based on the given image points, intrinsic parameters, distortion model, and extrinsic parameters.

    The process to compute the rays is as follows:

    1. The ``image_points`` (:math:`\vec{x}_i`) are normalized by the inverse intrinsic matrix transformation to obtain the ``distorted_points`` (:math:`\vec{x}_d`).
    2. The ``distorted_points`` (:math:`\vec{x}_d`) are undistorted by the distortion model using the coefficients :math:`\{\lambda_1, \lambda_2, \lambda_3, \ldots\}` to obtain the ``normalized_points`` (:math:`\vec{x}_n`).
    3. The ``normalized_points`` (:math:`\vec{x}_n`) are used to compute the rays in the world coordinate system using the extrinsic parameters to obtain the ``rays``.

    The ray structure is as follows:

    - The first 3 elements are the origin of the ray in the world coordinate system.
    - The last 3 elements are the direction of the ray in the world coordinate system. The direction vector is normalized.

    .. seealso::

        - :class:`pycvcam.core.Rays` for the rays structure.

    .. note::

        The expected ``image_points`` can be extracted from the ``pixel_points`` by swaping the axes.

    .. warning::

        The points are converting to float before applying the inverse transformation.
        See :class:`pycvcam.core.Package` for more details on the default data types used in the package.

    Parameters
    ----------
    image_points : ArrayLike
        The 2D image points in the camera normalized coordinate system. Shape (..., 2)

    intrinsic : Optional[Intrinsic]
        The intrinsic transformation to be applied to the image points.
        If None, a no intrinsic transformation is applied (i.e., identity transformation).

    distortion : Optional[Distortion]
        The distortion model to be applied to the normalized points.
        If None, a no distortion transformation is applied (i.e., identity transformation).

    extrinsic : Optional[Extrinsic]
        The extrinsic transformation (rotation and translation) to be applied to the normalized points.
        If None, a no extrinsic transformation is applied (i.e., identity transformation).

    transpose : bool, optional
        If True, the input image points are transposed before processing, the input shape is expected to be (2, ...) instead of (..., 2) and the output shape will be (6, ...).
        Default is False.

    inverse_intrinsic_kwargs : Optional[Dict], optional
        Additional keyword arguments to be passed to the intrinsic transformation's
        inverse method (``intrinsic._inverse_transform``).
        Default is None.

    inverse_distortion_kwargs : Optional[Dict], optional
        Additional keyword arguments to be passed to the distortion transformation's
        inverse method (``distortion._inverse_transform``).
        Default is None.

    ray_extrinsic_kwargs : Optional[Dict], optional
        Additional keyword arguments to be passed to the extrinsic transformation's
        method to compute the rays (``extrinsic._compute_rays``).
        Default is None.


    Returns
    -------
    Rays
        The rays in the world coordinate system.


    Example
    -------
    Create a simple example to construct the rays from an image to the scene:

    .. code-block:: python

        import numpy
        import cv2
        from pycvcam import compute_rays, Cv2Extrinsic, Cv2Intrinsic, Cv2Distortion

        # Read the image :
        image = cv2.imread('image.jpg')
        image_height, image_width = image.shape[:2]

        # Construct the intrinsic transformation :
        intrinsic = Cv2Intrinsic.from_matrix(numpy.array([[1000, 0, image_width / 2],
                                                          [0, 1000, image_height / 2],
                                                          [0, 0, 1]]))

        # Construct the distortion transformation:
        distortion = Cv2Distortion(parameters=numpy.array([0.1, -0.05, 0, 0, 0]))

        # Construct the extrinsic transformation:
        extrinsic = Cv2Extrinsic.from_rt(rvec=[0.1, 0.2, 0.3], tvec=[0, 0, 5])

        # Define the image points (e.g., pixels in the image):
        pixel_points = numpy.indices((image_height, image_width)) # shape (2, H, W)
        pixel_points = pixel_points.reshape(2, -1).T  # shape (H*W, 2) WARNING: [H, W -> Y, X]
        image_points = pixel_points[:, [1, 0]]  # Swap to [X, Y] format

        # Throw rays from the image points to the scene:
        rays = compute_rays(image_points, intrinsic, distortion, extrinsic, transpose=False).rays

        # Here `rays` will contain the origin and direction of the rays in the world coordinate system with shape (..., 6).
        # rays[i, :] = [origin_x, origin_y, origin_z, direction_x, direction_y, direction_z]

    """
    # Set the default values if None
    if intrinsic is None:
        intrinsic = NoIntrinsic()
    if distortion is None:
        distortion = NoDistortion()
    if extrinsic is None:
        extrinsic = NoExtrinsic()

    if inverse_intrinsic_kwargs is None:
        inverse_intrinsic_kwargs = {}
    if inverse_distortion_kwargs is None:
        inverse_distortion_kwargs = {}
    if ray_extrinsic_kwargs is None:
        ray_extrinsic_kwargs = {}

    # Check the types of the parameters
    if not isinstance(intrinsic, Intrinsic):
        raise ValueError("intrinsic must be an instance of the Intrinsic class")
    if not intrinsic.is_set():
        raise ValueError(
            "The intrinsic object must be ready to transform the points, check is_set() method."
        )
    if not isinstance(distortion, Distortion):
        raise ValueError("distortion must be an instance of the Distortion class.")
    if not distortion.is_set():
        raise ValueError(
            "The distortion object must be ready to transform the points, check is_set() method."
        )
    if not isinstance(extrinsic, Extrinsic):
        raise ValueError("extrinsic must be an instance of the Extrinsic class")
    if not extrinsic.is_set():
        raise ValueError(
            "The extrinsic object must be ready to transform the points, check is_set() method."
        )

    if not isinstance(inverse_intrinsic_kwargs, dict):
        raise ValueError("inverse_intrinsic_kwargs must be a dictionary")
    if not isinstance(inverse_distortion_kwargs, dict):
        raise ValueError("inverse_distortion_kwargs must be a dictionary")
    if not isinstance(ray_extrinsic_kwargs, dict):
        raise ValueError("ray_extrinsic_kwargs must be a dictionary")

    if not isinstance(transpose, bool):
        raise ValueError("transpose must be a boolean value")

    # Create the array of points
    image_points = numpy.asarray(image_points, dtype=numpy.float64)

    # Transpose the points if needed
    if transpose:
        image_points = numpy.moveaxis(image_points, 0, -1)  # (2, ...) -> (..., 2)

    # Extract the original shape
    shape = image_points.shape  # (..., 2)

    # Flatten the points along the last axis
    image_points = image_points.reshape(
        -1, shape[-1]
    )  # shape (..., 2) -> shape (n_points, 2)

    # Check the shape of the points
    if image_points.ndim != 2 or image_points.shape[1] != 2:
        raise ValueError(
            f"The points must be in the shape (..., 2) or (2, ...) if ``transpose`` is True. Got {image_points.shape} instead and transpose is {transpose}."
        )

    n_points = image_points.shape[0]  # n_points
    output_points = image_points

    # Realize the transformation:
    if not isinstance(intrinsic, NoIntrinsic):
        output_points, _, _ = intrinsic._inverse_transform(
            output_points, dx=False, dp=False, **inverse_intrinsic_kwargs
        )  # shape (n_points, 2) -> shape (n_points, 2)
    if not isinstance(distortion, NoDistortion):
        output_points, _, _ = distortion._inverse_transform(
            output_points, dx=False, dp=False, **inverse_distortion_kwargs
        )

    # Always use the extrinsic transformation to compute the rays:
    rays = extrinsic._compute_rays(
        output_points, **ray_extrinsic_kwargs
    )  # shape (n_points, 2) -> shape (n_points, 6)

    # Reshape the rays  back to the original shape
    rays = rays.reshape((*shape[:-1], 6))  # shape (n_points, 6) -> (..., 6)

    # Transpose the rays back to the original shape if needed
    if transpose:
        rays = numpy.moveaxis(rays, -1, 0)  # (..., 6) -> (6, ...)

    return Rays(rays=rays, transpose=transpose)
