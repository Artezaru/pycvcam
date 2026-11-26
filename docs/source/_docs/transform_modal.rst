.. currentmodule:: pycvcam

TransformModal Class
========================================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top

.. note::

    See the main :class:`pycvcam.Transform` documentation for more details on how to use transformations.

TransformModal Class
---------------------------

.. autoclass:: TransformModal


Accessing sub-Transform object
------------------------------------------
The following attributes and methods are available for accessing the individual Transform objects that make up a TransformModal

.. autosummary::
   :toctree: ../_autosummary/

   TransformModal.get_transform


Modified methods of TransformModal objects
--------------------------------------------------------------
The following methods are modified for TransformModal objects to handle 
the composition of multiple transformations:

.. autosummary::
   :toctree: ../_autosummary/

   TransformModal.copy
   TransformModal.from_dict
   TransformModal.to_dict
   TransformModal.__repr__


Performing transformations with TransformModal objects
--------------------------------------------------------------

.. autosummary::
   :toctree: ../_autosummary/

   TransformModal._transform
   TransformModal._inverse_transform