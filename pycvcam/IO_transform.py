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

import json
import os
from typing import Type, Optional

from .core.transform import Transform

from .core.transform_composition import TransformComposition
from .core.transform_modal import TransformModal
from .core.transform_masked import TransformMasked

from .distortion_objects.cv2_distortion import Cv2Distortion
from .distortion_objects.zernike_distortion import ZernikeDistortion
from .distortion_objects.no_distortion import NoDistortion

from .intrinsic_objects.cv2_intrinsic import Cv2Intrinsic
from .intrinsic_objects.skew_intrinsic import SkewIntrinsic
from .intrinsic_objects.no_intrinsic import NoIntrinsic

from .extrinsic_objects.cv2_extrinsic import Cv2Extrinsic
from .extrinsic_objects.no_extrinsic import NoExtrinsic
from .extrinsic_objects.orthographic_extrinsic import OrthographicExtrinsic


from .__version__ import __version__
import datetime


def _get_transform_class_from_type(transform_type: str) -> Type[Transform]:
    """
    Helper function to get the Transform class from the 'type' string in the JSON file.

    Parameters
    ----------
    transform_type: str
        The type string from the JSON file, e.g. "Cv2Distortion".

    Returns
    -------
    Type[Transform]
        The corresponding Transform class.
    """
    # Mapping of type strings to Transform classes
    transform_classes = {
        "TransformComposition": TransformComposition,
        "TransformModal": TransformModal,
        "TransformMasked": TransformMasked,
        "Cv2Distortion": Cv2Distortion,
        "ZernikeDistortion": ZernikeDistortion,
        "NoDistortion": NoDistortion,
        "Cv2Intrinsic": Cv2Intrinsic,
        "SkewIntrinsic": SkewIntrinsic,
        "NoIntrinsic": NoIntrinsic,
        "Cv2Extrinsic": Cv2Extrinsic,
        "NoExtrinsic": NoExtrinsic,
        "OrthographicExtrinsic": OrthographicExtrinsic,
    }

    if transform_type not in transform_classes:
        raise ValueError(
            f"Unknown transform type: {transform_type} in the defined transform classes."
        )

    return transform_classes[transform_type]


def read_transform(file_path, cls: Optional[Type[Transform]] = None) -> Transform:
    """
    Convenience function to read a Transform object from a JSON file.

    .. seealso::

        :meth:`pycvcam.core.Transform.to_json` for the corresponding method to write a Transform
        object to JSON format. The JSON file must contain the following keys: 'parameters', 'constants', and optional 'type'.

    .. important::

        This function only works with the default Transform subclasses defined in pycvcam.
        If you have a custom Transform subclass, you should implement
        your own reading function that uses the :meth:`pycvcam.core.Transform.from_json` method directly.

    Parameters
    ----------
    file_path: str
        The path to the JSON file to read from.

    cls: Optional[Type[Transform]]
        The class of the Transform object to create. If None, the typewill be determined
        from the 'type' key in the JSON file.


    Returns
    -------
    Transform
        An instance of the specified Transform subclass with parameters and constants loaded from the JSON file.
    """
    file_path = os.path.expanduser(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError("Transform file not found.")

    # Read the JSON file
    with open(file_path, "r") as f:
        transform_data = json.load(f)

    if not isinstance(transform_data, dict):
        raise ValueError("Invalid transform data format, expected a JSON object.")

    # Type Checking
    if cls is None:
        if "type" not in transform_data:
            raise ValueError(
                "Missing 'type' key in transform data. Cannot determine Transform class."
            )
        cls = _get_transform_class_from_type(transform_data["type"])

    if not issubclass(cls, Transform):
        raise TypeError("Expected a Transform subclass.")

    # Load the Transform object from the JSON data
    transform = cls.from_json(filepath=file_path)
    return transform


def write_transform(file_path, transform: Transform) -> None:
    """
    Convenience function to write a Transform object to a JSON file.

    .. seealso::

        :meth:`pycvcam.core.Transform.to_json` for the corresponding method to convert a Transform
        object to JSON format.

    .. important::

        This function only works with the default Transform subclasses defined in pycvcam.
        If you have a custom Transform subclass, you should implement
        your own writing function that uses the :meth:`pycvcam.core.Transform.to_json` method directly.

    Parameters
    ----------
    file_path: str
        The path to the JSON file to write to.

    transform: Transform
        The Transform object to write to the JSON file.

    Returns
    -------
    None
        This function does not return anything, it writes the Transform object to the specified JSON file.

    """
    if not isinstance(transform, Transform):
        raise TypeError("Expected a Transform object.")

    transform.to_json(file_path)
