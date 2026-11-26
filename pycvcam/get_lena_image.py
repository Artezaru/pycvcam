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

from importlib import resources
import cv2
import numpy


def get_lena_image() -> numpy.ndarray:
    r"""
    Get the Lena image as a numpy array.
    This function loads the Lena image from the package resources and returns it as a
    numpy array that can be used as a texture in visualizations.

    .. figure:: /_static/textures/lena_image.png
        :alt: Lena image
        :align: center
        :width: 200px

    Returns
    -------
    :class:`numpy.ndarray`
        The Lena image as a numpy array with shape (474, 474) and dtype uint8.

    """
    path = resources.files("pycvcam.resources") / "lena_image.png"
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    image = numpy.asarray(image, dtype=numpy.uint8)
    return image
