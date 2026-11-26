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

from .__version__ import __version__

__all__ = [
    "__version__",
]

from .core.transform import Transform
from .core.transform_result import TransformResult
from .core.transform_composition import TransformComposition
from .core.transform_modal import TransformModal
from .core.transform_masked import TransformMasked
from .core.intrinsic import Intrinsic
from .core.extrinsic import Extrinsic
from .core.distortion import Distortion
from .core.rays import Rays

__all__.extend(
    [
        "Transform",
        "TransformResult",
        "TransformComposition",
        "TransformModal",
        "TransformMasked",
        "Intrinsic",
        "Extrinsic",
        "Distortion",
        "Rays",
    ]
)

from .extrinsic_objects.no_extrinsic import NoExtrinsic
from .extrinsic_objects.cv2_extrinsic import Cv2Extrinsic
from .extrinsic_objects.orthographic_extrinsic import OrthographicExtrinsic

__all__.extend(["NoExtrinsic", "Cv2Extrinsic", "OrthographicExtrinsic"])

from .intrinsic_objects.no_intrinsic import NoIntrinsic
from .intrinsic_objects.cv2_intrinsic import Cv2Intrinsic
from .intrinsic_objects.skew_intrinsic import SkewIntrinsic

__all__.extend(["NoIntrinsic", "Cv2Intrinsic", "SkewIntrinsic"])

from .distortion_objects.no_distortion import NoDistortion
from .distortion_objects.cv2_distortion import Cv2Distortion
from .distortion_objects.zernike_distortion import ZernikeDistortion

__all__.extend(
    ["NoDistortion", "Cv2Distortion", "ZernikeDistortion", "FisheyeDistortion"]
)

from .distorting_image import undistort_image, distort_image
from .distorting_points import undistort_points, distort_points
from .project_points import project_points
from .compute_rays import compute_rays
from .optical_flow import (
    compute_optical_flow,
    display_optical_flow,
    display_optical_flow_quiver,
)

__all__.extend(
    [
        "undistort_image",
        "undistort_points",
        "distort_image",
        "distort_points",
        "project_points",
        "compute_rays",
        "compute_optical_flow",
        "display_optical_flow",
        "display_optical_flow_quiver",
    ]
)

from .get_lena_image import get_lena_image

__all__.extend(["get_lena_image"])

from .IO_transform import read_transform, write_transform

__all__.extend(["read_transform", "write_transform"])

from .optimize.optimize_parameters import (
    optimize_parameters_gn,
    optimize_parameters_trf,
    optimize_parameters_lm,
    optimize_chains_gn,
    optimize_chains_trf,
    optimize_chains_lm,
    optimize_camera_gn,
    optimize_camera_trf,
    optimize_camera_lm,
)
from .optimize.optimize_input_points import (
    optimize_input_points,
    optimize_input_points_gn,
    optimize_chains_input_points_gn,
)
from .optimize.optimize_rays import optimize_rays_intersect

__all__.extend(
    [
        "optimize_parameters_gn",
        "optimize_parameters_trf",
        "optimize_parameters_lm",
        "optimize_chains_gn",
        "optimize_chains_trf",
        "optimize_chains_lm",
        "optimize_camera_gn",
        "optimize_camera_trf",
        "optimize_camera_lm",
        "optimize_input_points",
        "optimize_input_points_gn",
        "optimize_chains_input_points_gn",
        "optimize_rays_intersect",
    ]
)

from .optimize.optimize_parameters_lsgn import (
    build_optimize_parameters_RJ_functions,
)

__all__.extend(
    [
        "build_optimize_parameters_RJ_functions",
    ]
)
