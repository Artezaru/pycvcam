.. currentmodule:: pycvcam

TransformComposition Class
===============================================

.. contents:: Table of Contents
   :local:
   :depth: 2
   :backlinks: top

.. note::

   See the main :class:`pycvcam.Transform` documentation for more details on how to use transformations.
   

TransformComposition Class
---------------------------

.. autoclass:: TransformComposition


Accessing sub-Transform objects
------------------------------------------
The following attributes and methods are available for accessing the individual Transform objects that make up a TransformComposition:

.. autosummary::
   :toctree: ../_autosummary/

   TransformComposition.n_transforms
   TransformComposition.get_transform
   TransformComposition.get_transforms


Modified methods of TransformComposition objects
--------------------------------------------------------------
The following methods are modified for TransformComposition objects to handle 
the composition of multiple transformations:

.. autosummary::
   :toctree: ../_autosummary/

   TransformComposition.copy
   TransformComposition.from_dict
   TransformComposition.to_dict
   TransformComposition.__repr__


Performing transformations with TransformComposition objects
--------------------------------------------------------------

.. autosummary::
   :toctree: ../_autosummary/

   TransformComposition._transform
   TransformComposition._inverse_transform