API Reference
==============

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top


This section contains a detailed description of the functions, modules, and objects included in ``pycvcam``. The reference describes how the methods work and which parameters can be used. It assumes that you have an understanding of the key concepts.
The API is organized into several sections, each corresponding to a specific aspect of the package.

Transformations Classes
------------------------------------------------

The package provides a set of transformations that can be applied to process the transformation from the ``world_points`` to the ``image_points``.


Abstract base classes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each tranformation model is a subclass of the abstract base class :class:`pycvcam.Transform`, which defines the common interface for all transformations used in ``pycvcam``.
The typical subclasses of :class:`pycvcam.Transform` are:

- :doc:`Transform <_docs/transform>`: The base class for transformations, which defines the interface for applying transformations to points.
- :doc:`Intrinsic <_docs/intrinsic>`: The base class for intrinsic transformations, which defines the interface for applying intrinsic transformations to points.
- :doc:`Distortion <_docs/distortion>`: The base class for distortion transformations, which defines the interface for applying distortion transformations to points.
- :doc:`Extrinsic <_docs/extrinsic>`: The base class for extrinsic transformations, which defines the interface for applying extrinsic transformations to points.

Each of these classes defines : 

- ``parameters`` (property) : The parameters of the transformation that are optimisable and the jacobians are computed with respect to these parameters.
- ``constants`` (property) : The parameters of the transformation that are not optimisable and the jacobians are not computed with respect to these parameters.

- ``transform`` (method) : The method to apply the transformation to points, which returns a data class containing the transformed points and the jacobians of the transformation with respect to the parameters and the input points.
- ``inverse_transform`` (method) : The method to apply the inverse transformation to points, which returns a data class containing the transformed points and the jacobians of the inverse transformation with respect to the parameters and the input points.

.. toctree::
   :maxdepth: 1
   :hidden:

   ./_docs/transform.rst
   ./_docs/intrinsic.rst
   ./_docs/distortion.rst
   ./_docs/extrinsic.rst

Data classes for transformation results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Each transformation method returns a data class containing the transformed points and optionally the jacobians of the transformation.
The typical data classes for transformation results are:

- :doc:`TransformResult <_docs/transform_result>`: The data class for storing the results of transformations, which defines the structure for storing the transformed points and respected jacobians.
- :doc:`Rays <_docs/rays>`: The data class for storing rays, which defines the structure for storing the origin and direction of rays in 3D space.

.. toctree::
   :maxdepth: 1
   :hidden:

   ./_docs/transform_result.rst
   ./_docs/rays.rst


Implemented transformations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The package provides a set of implemented transformations that can be used to process the 
transformation from the ``world_points`` to the ``image_points``. 
These transformations are organized into three main categories:

- :doc:`Extrinsic Transformations <_docs/implemented_extrinsic>`: The implemented extrinsic transformations that can be used to transform from the world coordinate system to the camera coordinate system.
- :doc:`Distortion Transformations <_docs/implemented_distortion>`: The implemented distortion transformations that can be used to transform from the normalized camera coordinates to the distorted image coordinates.
- :doc:`Intrinsic Transformations <_docs/implemented_intrinsic>`: The implemented intrinsic transformations that can be used to transform from the distorted image coordinates to the pixel coordinates.

Furthermore, the package provides a set of implemented transformation assemblies that can be used to compose multiple transformations together to create complex transformations by combining simpler ones.

- :doc:`Transformations Assembly <_docs/implemented_assembly>`: The implemented transformation assemblies that can be used to compose multiple transformations together to create complex transformations by combining simpler ones.

.. grid:: 2

    .. grid-item-card::
      :img-top: /_static/_icons/objects.png
      :text-align: center

      Implemented Extrinsic
      ^^^

      This section provide the implemented ``Extrinsic`` transformation models in the package from
      the ``world_points`` to the ``normalized_points``.

      +++

      .. button-ref:: _docs/implemented_extrinsic
         :expand:
         :color: secondary
         :click-parent:

         To the extrinsic models reference guide

    .. grid-item-card::
      :img-top: /_static/_icons/objects.png
      :text-align: center

      Implemented Distortion
      ^^^

      This section provide the implemented ``Distortion`` transformation models in the package from
      the ``normalized_points`` to the ``distorted_points``.

      +++

      .. button-ref:: _docs/implemented_distortion
         :expand:
         :color: secondary
         :click-parent:

         To the distortion models reference guide


.. grid:: 2

    .. grid-item-card:: 
      :img-top: /_static/_icons/objects.png
      :text-align: center

      Implemented Intrinsic
      ^^^

      This section provide the implemented ``Intrinsic`` transformation models in the package from
      the ``distorted_points`` to the ``image_points``.

      +++

      .. button-ref:: _docs/implemented_intrinsic
         :expand:
         :color: secondary
         :click-parent:

         To the intrinsic models reference guide


    .. grid-item-card::
      :img-top: /_static/_icons/objects.png
      :text-align: center

      Implemented Transformations Assembly
      ^^^

      This section provide the implemented transformation assemblies that can be used to 
      compose multiple transformations together to create complex transformations by combining simpler ones.

      +++

      .. button-ref:: _docs/implemented_assembly
            :expand:
            :color: secondary
            :click-parent:

            To the transformations assembly reference guide


.. toctree::
   :maxdepth: 1
   :hidden:

   ./_docs/implemented_extrinsic.rst
   ./_docs/implemented_distortion.rst
   ./_docs/implemented_intrinsic.rst
   ./_docs/implemented_assembly.rst


Write and read transformations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To save and load transformations, the package provides the following functions:

- :doc:`Write (write_transform) <_docs/write_transform>`: A function to save a transformation object to a Json file.
- :doc:`Read (read_transform) <_docs/read_transform>`: A function to load a transformation object from a Json file.

.. toctree::
   :maxdepth: 1
   :hidden:

   ./_docs/write_transform.rst
   ./_docs/read_transform.rst


Process basic transformations with ``pycvcam``
--------------------------------------------------------

The package ``pycvcam`` provides a set of transformation processes that can be used to apply the transformations to points or images.
The implemented processes are the following:

- :doc:`Distort and Undistort Images <_docs/distorting_images>`: A process to distort and undistort an image using a distortion model and an intrinsic model.
- :doc:`Distort and Undistort Points <_docs/distorting_points>`: A process to distort and undistort points using a distortion model and an intrinsic model.
- :doc:`Project Points <_docs/project_points>`: A process to project points from the world coordinate system to the image coordinate system using an extrinsic model, a distortion model, and an intrinsic model.
- :doc:`Compute Rays <_docs/compute_rays>`: A process to compute rays from the camera center to the world points using an extrinsic model and a distortion model.
- :doc:`Compute Optical Flow <_docs/optical_flow>`: A process to compute the optical flow between two images using the DIS method of OpenCV.

.. toctree::
   :maxdepth: 1
   :hidden:

   ./_docs/distorting_images.rst
   ./_docs/distorting_points.rst
   ./_docs/project_points.rst
   ./_docs/compute_rays.rst
   ./_docs/optical_flow.rst


See the section :doc:`Usage <usage>` for more details and examples on how to use these processes.


Optimisation processes
----------------------

The package provides a set of optimisation processes that can be used to estimate the parameters of the transformations.

- :doc:`Optimize Parameters <_docs/optimize_parameters>`: A process to optimize the parameters of the transformation using Gaussian-Newton gradient or Trust Region Reflective optimization.
- :doc:`Optimize Input Points <_docs/optimize_input_points>`: A process to optimize the input points of a transformation using Gaussian-Newton gradient descent optimization.
- :doc:`Optimize Rays Intersection <_docs/optimize_rays_intersection>`: A process to optimize the intersection point of multiple rays using a least squares optimization.

.. toctree::
   :maxdepth: 1
   :hidden:

   ./_docs/optimize_parameters.rst
   ./_docs/optimize_input_points.rst
   ./_docs/optimize_rays_intersection.rst
   