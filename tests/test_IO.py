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

import pytest
import pycvcam
import numpy
import shutil
import os

from pycvcam import (
    TransformComposition,
    TransformModal,
    TransformMasked,
    Cv2Distortion,
    ZernikeDistortion,
    NoDistortion,
    Cv2Intrinsic,
    SkewIntrinsic,
    NoIntrinsic,
    Cv2Extrinsic,
    NoExtrinsic,
    OrthographicExtrinsic,
    read_transform,
    write_transform,
)

_COPY = True


def test_IO_Cv2Distortion(tmp_path):
    distortion = Cv2Distortion(parameters=[0.01, 0.02, 0.03, 0.04, 0.05])
    file = tmp_path / "cv2_distortion.json"

    # First with 'to_json' and 'from_json'
    print("Testing Cv2Distortion JSON serialization...")
    distortion.to_json(file)
    loaded_distortion = Cv2Distortion.from_json(file)
    assert isinstance(loaded_distortion, Cv2Distortion)
    numpy.testing.assert_array_equal(
        distortion.parameters, loaded_distortion.parameters
    )

    # Then with 'write_transform' and 'read_transform'
    print("Testing Cv2Distortion read_transform/write_transform...")
    write_transform(file, distortion)
    loaded_distortion_2 = read_transform(file, Cv2Distortion)
    assert isinstance(loaded_distortion_2, Cv2Distortion)
    numpy.testing.assert_array_equal(
        distortion.parameters, loaded_distortion_2.parameters
    )

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing Cv2Distortion read_transform/write_transform directly...")
    write_transform(file, distortion)
    loaded_distortion_3 = read_transform(file)
    assert isinstance(loaded_distortion_3, Cv2Distortion)
    numpy.testing.assert_array_equal(
        distortion.parameters, loaded_distortion_3.parameters
    )

    # Copy the file to a new location to inspect it manually if needed
    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "cv2_distortion.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_Cv2Distortion_empty(tmp_path):
    distortion = Cv2Distortion(n_params=5)
    file = tmp_path / "cv2_distortion_empty.json"
    # Ensure raise error if parameters is None but n_params is set
    with pytest.raises(ValueError):
        distortion.to_json(file)

    distortion = Cv2Distortion(n_params=0)
    file = tmp_path / "cv2_distortion_empty_zero.json"
    distortion.to_json(file)
    loaded_distortion = Cv2Distortion.from_json(file)
    assert isinstance(loaded_distortion, Cv2Distortion)
    numpy.testing.assert_array_equal(
        distortion.parameters, loaded_distortion.parameters
    )

    if _COPY:
        dest = os.path.join(
            os.getcwd(), "tests", "IO", "cv2_distortion_empty_zero.json"
        )
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_ZernikeDistortion(tmp_path):
    distortion = ZernikeDistortion(parameters=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    file = tmp_path / "zernike_distortion.json"

    # First with 'to_json' and 'from_json'
    print("Testing ZernikeDistortion JSON serialization...")
    distortion.to_json(file)
    loaded_distortion = ZernikeDistortion.from_json(file)
    assert isinstance(loaded_distortion, ZernikeDistortion)
    numpy.testing.assert_array_equal(
        distortion.parameters, loaded_distortion.parameters
    )

    # Then with 'write_transform' and 'read_transform'
    print("Testing ZernikeDistortion read_transform/write_transform...")
    write_transform(file, distortion)
    loaded_distortion_2 = read_transform(file, ZernikeDistortion)
    assert isinstance(loaded_distortion_2, ZernikeDistortion)
    numpy.testing.assert_array_equal(
        distortion.parameters, loaded_distortion_2.parameters
    )

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing ZernikeDistortion read_transform/write_transform directly...")
    write_transform(file, distortion)
    loaded_distortion_3 = read_transform(file)
    assert isinstance(loaded_distortion_3, ZernikeDistortion)
    numpy.testing.assert_array_equal(
        distortion.parameters, loaded_distortion_3.parameters
    )

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "zernike_distortion.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_ZernikeDistortion_empty(tmp_path):
    distortion = ZernikeDistortion(n_params=6)
    file = tmp_path / "zernike_distortion_empty.json"
    # Ensure raise error if parameters is None but n_params is set
    with pytest.raises(ValueError):
        distortion.to_json(file)

    distortion = ZernikeDistortion(n_params=0)
    file = tmp_path / "zernike_distortion_empty_zero.json"
    distortion.to_json(file)
    loaded_distortion = ZernikeDistortion.from_json(file)
    assert isinstance(loaded_distortion, ZernikeDistortion)
    numpy.testing.assert_array_equal(
        distortion.parameters, loaded_distortion.parameters
    )

    if _COPY:
        dest = os.path.join(
            os.getcwd(), "tests", "IO", "zernike_distortion_empty_zero.json"
        )
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_NoDistortion(tmp_path):
    distortion = NoDistortion()
    file = tmp_path / "no_distortion.json"

    # First with 'to_json' and 'from_json'
    print("Testing NoDistortion JSON serialization...")
    distortion.to_json(file)
    loaded_distortion = NoDistortion.from_json(file)
    assert isinstance(loaded_distortion, NoDistortion)

    # Then with 'write_transform' and 'read_transform'
    print("Testing NoDistortion read_transform/write_transform...")
    write_transform(file, distortion)
    loaded_distortion_2 = read_transform(file, NoDistortion)
    assert isinstance(loaded_distortion_2, NoDistortion)

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing NoDistortion read_transform/write_transform directly...")
    write_transform(file, distortion)
    loaded_distortion_3 = read_transform(file)
    assert isinstance(loaded_distortion_3, NoDistortion)

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "no_distortion.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_Cv2Intrinsic(tmp_path):
    intrinsic = Cv2Intrinsic(parameters=[800.0, 800.0, 320.0, 240.0])
    file = tmp_path / "cv2_intrinsic.json"

    # First with 'to_json' and 'from_json'
    print("Testing Cv2Intrinsic JSON serialization...")
    intrinsic.to_json(file)
    loaded_intrinsic = Cv2Intrinsic.from_json(file)
    assert isinstance(loaded_intrinsic, Cv2Intrinsic)
    numpy.testing.assert_array_equal(intrinsic.parameters, loaded_intrinsic.parameters)

    # Then with 'write_transform' and 'read_transform'
    print("Testing Cv2Intrinsic read_transform/write_transform...")
    write_transform(file, intrinsic)
    loaded_intrinsic_2 = read_transform(file, Cv2Intrinsic)
    assert isinstance(loaded_intrinsic_2, Cv2Intrinsic)
    numpy.testing.assert_array_equal(
        intrinsic.parameters, loaded_intrinsic_2.parameters
    )

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing Cv2Intrinsic read_transform/write_transform directly...")
    write_transform(file, intrinsic)
    loaded_intrinsic_3 = read_transform(file)
    assert isinstance(loaded_intrinsic_3, Cv2Intrinsic)
    numpy.testing.assert_array_equal(
        intrinsic.parameters, loaded_intrinsic_3.parameters
    )

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "cv2_intrinsic.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_Cv2Intrinsic_empty(tmp_path):
    intrinsic = Cv2Intrinsic()
    file = tmp_path / "cv2_intrinsic_empty.json"
    with pytest.raises(ValueError):
        intrinsic.to_json(file)


def test_IO_SkewIntrinsic(tmp_path):
    intrinsic = SkewIntrinsic(parameters=[800.0, 800.0, 320.0, 240.0, 0.1])
    file = tmp_path / "skew_intrinsic.json"

    # First with 'to_json' and 'from_json'
    print("Testing SkewIntrinsic JSON serialization...")
    intrinsic.to_json(file)
    loaded_intrinsic = SkewIntrinsic.from_json(file)
    assert isinstance(loaded_intrinsic, SkewIntrinsic)
    numpy.testing.assert_array_equal(intrinsic.parameters, loaded_intrinsic.parameters)

    # Then with 'write_transform' and 'read_transform'
    print("Testing SkewIntrinsic read_transform/write_transform...")
    write_transform(file, intrinsic)
    loaded_intrinsic_2 = read_transform(file, SkewIntrinsic)
    assert isinstance(loaded_intrinsic_2, SkewIntrinsic)
    numpy.testing.assert_array_equal(
        intrinsic.parameters, loaded_intrinsic_2.parameters
    )

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing SkewIntrinsic read_transform/write_transform directly...")
    write_transform(file, intrinsic)
    loaded_intrinsic_3 = read_transform(file)
    assert isinstance(loaded_intrinsic_3, SkewIntrinsic)
    numpy.testing.assert_array_equal(
        intrinsic.parameters, loaded_intrinsic_3.parameters
    )

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "skew_intrinsic.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_SkewIntrinsic_empty(tmp_path):
    intrinsic = SkewIntrinsic()
    file = tmp_path / "skew_intrinsic_empty.json"
    with pytest.raises(ValueError):
        intrinsic.to_json(file)


def test_IO_NoIntrinsic(tmp_path):
    intrinsic = NoIntrinsic()
    file = tmp_path / "no_intrinsic.json"

    # First with 'to_json' and 'from_json'
    print("Testing NoIntrinsic JSON serialization...")
    intrinsic.to_json(file)
    loaded_intrinsic = NoIntrinsic.from_json(file)
    assert isinstance(loaded_intrinsic, NoIntrinsic)

    # Then with 'write_transform' and 'read_transform'
    print("Testing NoIntrinsic read_transform/write_transform...")
    write_transform(file, intrinsic)
    loaded_intrinsic_2 = read_transform(file, NoIntrinsic)
    assert isinstance(loaded_intrinsic_2, NoIntrinsic)

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing NoIntrinsic read_transform/write_transform directly...")
    write_transform(file, intrinsic)
    loaded_intrinsic_3 = read_transform(file)
    assert isinstance(loaded_intrinsic_3, NoIntrinsic)

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "no_intrinsic.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_Cv2Extrinsic(tmp_path):
    extrinsic = Cv2Extrinsic(parameters=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    file = tmp_path / "cv2_extrinsic.json"

    # First with 'to_json' and 'from_json'
    print("Testing Cv2Extrinsic JSON serialization...")
    extrinsic.to_json(file)
    loaded_extrinsic = Cv2Extrinsic.from_json(file)
    assert isinstance(loaded_extrinsic, Cv2Extrinsic)
    numpy.testing.assert_array_equal(extrinsic.parameters, loaded_extrinsic.parameters)

    # Then with 'write_transform' and 'read_transform'
    print("Testing Cv2Extrinsic read_transform/write_transform...")
    write_transform(file, extrinsic)
    loaded_extrinsic_2 = read_transform(file, Cv2Extrinsic)
    assert isinstance(loaded_extrinsic_2, Cv2Extrinsic)
    numpy.testing.assert_array_equal(
        extrinsic.parameters, loaded_extrinsic_2.parameters
    )

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing Cv2Extrinsic read_transform/write_transform directly...")
    write_transform(file, extrinsic)
    loaded_extrinsic_3 = read_transform(file)
    assert isinstance(loaded_extrinsic_3, Cv2Extrinsic)
    numpy.testing.assert_array_equal(
        extrinsic.parameters, loaded_extrinsic_3.parameters
    )

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "cv2_extrinsic.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_Cv2Extrinsic_empty(tmp_path):
    extrinsic = Cv2Extrinsic()
    file = tmp_path / "cv2_extrinsic_empty.json"
    with pytest.raises(ValueError):
        extrinsic.to_json(file)


def test_IO_NoExtrinsic(tmp_path):
    extrinsic = NoExtrinsic()
    file = tmp_path / "no_extrinsic.json"

    # First with 'to_json' and 'from_json'
    print("Testing NoExtrinsic JSON serialization...")
    extrinsic.to_json(file)
    loaded_extrinsic = NoExtrinsic.from_json(file)
    assert isinstance(loaded_extrinsic, NoExtrinsic)

    # Then with 'write_transform' and 'read_transform'
    print("Testing NoExtrinsic read_transform/write_transform...")
    write_transform(file, extrinsic)
    loaded_extrinsic_2 = read_transform(file, NoExtrinsic)
    assert isinstance(loaded_extrinsic_2, NoExtrinsic)

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing NoExtrinsic read_transform/write_transform directly...")
    write_transform(file, extrinsic)
    loaded_extrinsic_3 = read_transform(file)
    assert isinstance(loaded_extrinsic_3, NoExtrinsic)

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "no_extrinsic.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_OrthographicExtrinsic(tmp_path):
    extrinsic = OrthographicExtrinsic(parameters=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    file = tmp_path / "orthographic_extrinsic.json"

    # First with 'to_json' and 'from_json'
    print("Testing OrthographicExtrinsic JSON serialization...")
    extrinsic.to_json(file)
    loaded_extrinsic = OrthographicExtrinsic.from_json(file)
    assert isinstance(loaded_extrinsic, OrthographicExtrinsic)
    numpy.testing.assert_array_equal(extrinsic.parameters, loaded_extrinsic.parameters)

    # Then with 'write_transform' and 'read_transform'
    print("Testing OrthographicExtrinsic read_transform/write_transform...")
    write_transform(file, extrinsic)
    loaded_extrinsic_2 = read_transform(file, OrthographicExtrinsic)
    assert isinstance(loaded_extrinsic_2, OrthographicExtrinsic)
    numpy.testing.assert_array_equal(
        extrinsic.parameters, loaded_extrinsic_2.parameters
    )

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing OrthographicExtrinsic read_transform/write_transform directly...")
    write_transform(file, extrinsic)
    loaded_extrinsic_3 = read_transform(file)
    assert isinstance(loaded_extrinsic_3, OrthographicExtrinsic)
    numpy.testing.assert_array_equal(
        extrinsic.parameters, loaded_extrinsic_3.parameters
    )

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "orthographic_extrinsic.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_OrthographicExtrinsic_empty(tmp_path):
    extrinsic = OrthographicExtrinsic()
    file = tmp_path / "orthographic_extrinsic_empty.json"
    with pytest.raises(ValueError):
        extrinsic.to_json(file)


def test_IO_TransformComposition(tmp_path):
    # Create a composition of transforms
    transform1 = Cv2Distortion(parameters=[0.01, 0.02, 0.03, 0.04, 0.05])
    transform2 = Cv2Intrinsic(parameters=[800.0, 800.0, 320.0, 240.0])
    transform3 = NoIntrinsic()
    composition = TransformComposition(transforms=[transform1, transform2, transform3])
    file = tmp_path / "transform_composition.json"

    # Test JSON serialization
    print("Testing TransformComposition JSON serialization...")
    composition.to_json(file)
    loaded_composition = TransformComposition.from_json(file)
    assert isinstance(loaded_composition, TransformComposition)
    assert len(loaded_composition.get_transforms()) == 3
    assert isinstance(loaded_composition.get_transforms()[0], Cv2Distortion)
    assert isinstance(loaded_composition.get_transforms()[1], Cv2Intrinsic)
    assert isinstance(loaded_composition.get_transforms()[2], NoIntrinsic)
    numpy.testing.assert_array_equal(
        transform1.parameters, loaded_composition.get_transforms()[0].parameters
    )
    numpy.testing.assert_array_equal(
        transform2.parameters, loaded_composition.get_transforms()[1].parameters
    )
    numpy.testing.assert_array_equal(
        transform3.parameters, loaded_composition.get_transforms()[2].parameters
    )
    numpy.testing.assert_array_equal(
        composition.parameters, loaded_composition.parameters
    )

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing TransformComposition read_transform/write_transform directly...")
    write_transform(file, composition)
    loaded_composition_2 = read_transform(file)
    assert isinstance(loaded_composition_2, TransformComposition)
    assert len(loaded_composition_2.get_transforms()) == 3
    assert isinstance(loaded_composition_2.get_transforms()[0], Cv2Distortion)
    assert isinstance(loaded_composition_2.get_transforms()[1], Cv2Intrinsic)
    assert isinstance(loaded_composition_2.get_transforms()[2], NoIntrinsic)
    numpy.testing.assert_array_equal(
        transform1.parameters, loaded_composition_2.get_transforms()[0].parameters
    )
    numpy.testing.assert_array_equal(
        transform2.parameters, loaded_composition_2.get_transforms()[1].parameters
    )
    numpy.testing.assert_array_equal(
        transform3.parameters, loaded_composition_2.get_transforms()[2].parameters
    )
    numpy.testing.assert_array_equal(
        composition.parameters, loaded_composition_2.parameters
    )

    # Then with 'write_transform' and 'read_transform'
    print("Testing TransformComposition write_transform/read_transform...")
    write_transform(file, composition)
    loaded_composition_3 = read_transform(file)
    assert isinstance(loaded_composition_3, TransformComposition)
    assert len(loaded_composition_3.get_transforms()) == 3
    assert isinstance(loaded_composition_3.get_transforms()[0], Cv2Distortion)
    assert isinstance(loaded_composition_3.get_transforms()[1], Cv2Intrinsic)
    assert isinstance(loaded_composition_3.get_transforms()[2], NoIntrinsic)
    numpy.testing.assert_array_equal(
        transform1.parameters, loaded_composition_3.get_transforms()[0].parameters
    )
    numpy.testing.assert_array_equal(
        transform2.parameters, loaded_composition_3.get_transforms()[1].parameters
    )
    numpy.testing.assert_array_equal(
        transform3.parameters, loaded_composition_3.get_transforms()[2].parameters
    )
    numpy.testing.assert_array_equal(
        composition.parameters, loaded_composition_3.parameters
    )

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "transform_composition.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_TransformModal(tmp_path):
    # Create a modal transform with multiple options
    transform = Cv2Distortion(parameters=[0.01, 0.02, 0.03, 0.04, 0.05])
    modes = numpy.array([[1, 0, 0, 1, 0], [0, 1, 0, 0, 1], [1, 1, 0, 0, 0]])
    modal = TransformModal(transform=transform, modes=modes)
    file = tmp_path / "transform_modal.json"

    # Test JSON serialization
    print("Testing TransformModal JSON serialization...")
    modal.to_json(file)
    loaded_modal = TransformModal.from_json(file)
    assert isinstance(loaded_modal, TransformModal)
    assert isinstance(loaded_modal.get_transform(), Cv2Distortion)
    numpy.testing.assert_array_equal(
        transform.parameters, loaded_modal.get_transform().parameters
    )
    numpy.testing.assert_array_equal(modes, loaded_modal.modes)
    numpy.testing.assert_array_equal(modal.parameters, loaded_modal.parameters)

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing TransformModal read_transform/write_transform directly...")
    write_transform(file, modal)
    loaded_modal_2 = read_transform(file)
    assert isinstance(loaded_modal_2, TransformModal)
    assert isinstance(loaded_modal_2.get_transform(), Cv2Distortion)
    numpy.testing.assert_array_equal(
        transform.parameters, loaded_modal_2.get_transform().parameters
    )
    numpy.testing.assert_array_equal(modes, loaded_modal_2.modes)
    numpy.testing.assert_array_equal(modal.parameters, loaded_modal_2.parameters)

    # Then with 'write_transform' and 'read_transform'
    print("Testing TransformModal write_transform/read_transform...")
    write_transform(file, modal)
    loaded_modal_3 = read_transform(file)
    assert isinstance(loaded_modal_3, TransformModal)
    assert isinstance(loaded_modal_3.get_transform(), Cv2Distortion)
    numpy.testing.assert_array_equal(
        transform.parameters, loaded_modal_3.get_transform().parameters
    )
    numpy.testing.assert_array_equal(modes, loaded_modal_3.modes)
    numpy.testing.assert_array_equal(modal.parameters, loaded_modal_3.parameters)

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "transform_modal.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_TransformMasked(tmp_path):
    # Create a masked transform with multiple options
    transform = Cv2Distortion(parameters=[0.01, 0.02, 0.03, 0.04, 0.05])
    mask = numpy.array([1, 0, 1, 0, 1])
    masked = TransformMasked(transform=transform, mask=mask)
    file = tmp_path / "transform_masked.json"

    # Test JSON serialization
    print("Testing TransformMasked JSON serialization...")
    masked.to_json(file)
    loaded_masked = TransformMasked.from_json(file)
    assert isinstance(loaded_masked, TransformMasked)
    assert isinstance(loaded_masked.get_transform(), Cv2Distortion)
    numpy.testing.assert_array_equal(
        transform.parameters, loaded_masked.get_transform().parameters
    )
    numpy.testing.assert_array_equal(mask, loaded_masked.mask)
    numpy.testing.assert_array_equal(masked.parameters, loaded_masked.parameters)

    # Then with 'read_transform' and 'write_transform' directly
    print("Testing TransformMasked read_transform/write_transform directly...")
    write_transform(file, masked)
    loaded_masked_2 = read_transform(file)
    assert isinstance(loaded_masked_2, TransformMasked)
    assert isinstance(loaded_masked_2.get_transform(), Cv2Distortion)
    numpy.testing.assert_array_equal(
        transform.parameters, loaded_masked_2.get_transform().parameters
    )
    numpy.testing.assert_array_equal(mask, loaded_masked_2.mask)
    numpy.testing.assert_array_equal(masked.parameters, loaded_masked_2.parameters)

    # Then with 'write_transform' and 'read_transform'
    print("Testing TransformMasked write_transform/read_transform...")
    write_transform(file, masked)
    loaded_masked_3 = read_transform(file)
    assert isinstance(loaded_masked_3, TransformMasked)
    assert isinstance(loaded_masked_3.get_transform(), Cv2Distortion)
    numpy.testing.assert_array_equal(
        transform.parameters, loaded_masked_3.get_transform().parameters
    )
    numpy.testing.assert_array_equal(mask, loaded_masked_3.mask)
    numpy.testing.assert_array_equal(masked.parameters, loaded_masked_3.parameters)

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "transform_masked.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")


def test_IO_combine_transforms(tmp_path):
    # Create a composition of transforms
    transform1 = Cv2Distortion(parameters=[0.01, 0.02, 0.03, 0.04, 0.05])
    transform2 = Cv2Intrinsic(parameters=[800.0, 800.0, 320.0, 240.0])
    transform3 = NoIntrinsic()
    transform4 = SkewIntrinsic(parameters=[800.0, 800.0, 320.0, 240.0, 0.1])
    composition1 = TransformComposition(transforms=[transform1, transform2, transform3])
    masked = TransformMasked(
        transform=composition1,
        mask=numpy.random.randint(0, 2, size=composition1.n_params),
    )
    composition2 = TransformComposition(transforms=[masked, transform4])
    modes = numpy.zeros((8, composition2.n_params), dtype=int)
    for i in range(modes.shape[0]):
        modes[i, :] = numpy.random.randint(0, 2, size=composition2.n_params)
    modal = TransformModal(transform=composition2, modes=modes)
    file = tmp_path / "combined_transforms.json"

    # Test JSON serialization
    print("Testing combined transforms JSON serialization...")
    modal.to_json(file)
    loaded_modal = TransformModal.from_json(file)
    assert isinstance(loaded_modal, TransformModal)
    assert isinstance(loaded_modal.get_transform(), TransformComposition)
    loaded_composition = loaded_modal.get_transform()
    assert isinstance(loaded_composition.get_transforms()[0], TransformMasked)
    loaded_masked = loaded_composition.get_transforms()[0]
    assert isinstance(loaded_masked.get_transform(), TransformComposition)
    loaded_inner_composition = loaded_masked.get_transform()
    assert isinstance(loaded_inner_composition.get_transforms()[0], Cv2Distortion)
    assert isinstance(loaded_inner_composition.get_transforms()[1], Cv2Intrinsic)
    assert isinstance(loaded_inner_composition.get_transforms()[2], NoIntrinsic)
    assert isinstance(loaded_composition.get_transforms()[1], SkewIntrinsic)
    numpy.testing.assert_array_equal(
        transform1.parameters, loaded_inner_composition.get_transforms()[0].parameters
    )
    numpy.testing.assert_array_equal(
        transform2.parameters, loaded_inner_composition.get_transforms()[1].parameters
    )
    numpy.testing.assert_array_equal(
        transform3.parameters, loaded_inner_composition.get_transforms()[2].parameters
    )
    numpy.testing.assert_array_equal(
        transform4.parameters, loaded_composition.get_transforms()[1].parameters
    )
    numpy.testing.assert_array_equal(modes, loaded_modal.modes)
    numpy.testing.assert_array_equal(modal.parameters, loaded_modal.parameters)

    if _COPY:
        dest = os.path.join(os.getcwd(), "tests", "IO", "combined_transforms.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)
        print(f"Copied {file} to {dest} for manual inspection.")
