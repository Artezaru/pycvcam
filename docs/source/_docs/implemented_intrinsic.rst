Implemented Intrinsic Transformations
=====================================

The ``pycvcam`` package provides a set of intrinsic transformation models 
for mapping 2D ``distorted_points`` to 2D ``image_points``. Each model implements
a different intrinsic projection strategy.

- :doc:`NoIntrinsic <no_intrinsic>`  
  Identity transformation: no intrinsic mapping is applied. The output
  image points are identical to the input ``distorted_points``.

- :doc:`Cv2Intrinsic <cv2_intrinsic>`  
  OpenCV-style intrinsic transformation: applies a linear mapping to the
  ``distorted_points`` using the intrinsic matrix :math:`K` with focal lengths
  and principal point :math:`(c_x, c_y)`.

- :doc:`SkewIntrinsic <skew_intrinsic>`  
  Extension of the OpenCV-style model including an additional skew
  parameter. Applies a linear transformation with focal lengths,
  principal point, and skew.

.. toctree::
   :maxdepth: 1
   :hidden:

   ./no_intrinsic.rst
   ./cv2_intrinsic.rst
   ./skew_intrinsic.rst