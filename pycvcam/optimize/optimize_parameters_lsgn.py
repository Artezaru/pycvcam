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

from typing import Callable, Dict, Optional, Sequence, Tuple, Union
from numpy.typing import ArrayLike
from numbers import Integral, Real, Integral
import numpy
import scipy

from ..core.transform import Transform
from ..core.transform_composition import TransformComposition


def build_optimize_parameters_RJ_functions(
    seq_transforms: Sequence[Transform],
    seq_chains: Sequence[Sequence[Integral]],
    seq_inputs: Sequence[ArrayLike],
    seq_outputs: Sequence[ArrayLike],
    seq_parameters: Optional[Sequence[ArrayLike]] = None,
    seq_kwargs: Optional[Sequence[Dict]] = None,
    seq_masks: Optional[Sequence[ArrayLike]] = None,
    filter_nans: bool = False,
    sparse: bool = False,
    _save_length: int = 1,
) -> Tuple[
    numpy.ndarray,
    Callable[[numpy.ndarray], numpy.ndarray],
    Callable[[numpy.ndarray], Union[numpy.ndarray, scipy.sparse.spmatrix]],
]:
    r"""
    Build the residual and Jacobian functions for the least squares optimization.
    The residual function computes the residuals between the transformed input points
    and the output points for each chain, while respecting the structure of the chains
    and the masks for the parameters.

    Lets :math:`(T_0, T_1, ..., T_{N_T-1})` be a tuple of :math:`N_T`
    :class:`Transform` objects, and :math:`(C_0, C_1, ..., C_{N_C-1})` be a
    tuple of :math:`N_C` chains of transformations.

    A chain :math:`C_i` is defined as a tuple of indices corresponding to the
    transformations in the chain. For example:

    .. code-block:: console

        C_0 = (1, 4, 8) -----> C_0(X) = T_8 ∘ T_4 ∘ T_1(X)

    For each chain :math:`C_i`, we have a set of input points :math:`X_i` and output
    points :math:`Y_i` we can build a residual function :math:`R_i` and a
    Jacobian function :math:`J_i` as follows:

    .. math::

        R_i(p) = Y_i - C_i(X_i; p)

    .. math::

        J_i(p) = -\frac{\partial C_i(X_i; p)}{\partial p} = \frac{\partial R_i(p)}{\partial p}

    where :math:`p` is the vector of parameters of the transformations in the chain,
    which is a subset of the parameters of all the transformations in
    :math:`(T_0, T_1, ..., T_{N_T-1})` defined by the masks.

    Then we can build the full residual function :math:`R` and Jacobian function
    :math:`J` for the least squares optimization by assembling the residuals and
    Jacobians of each chain, while respecting the structure of the chains and the
    masks for the parameters.

    .. note::

        To create the functions for an unique transformation,
        simply give a single transformation in seq_transforms
        and a single chain with the index 0 in seq_chains, with the corresponding input
        and output points in seq_inputs and seq_outputs.

    After creating the functions, simply pass them to the least squares optimization
    of the ``pysolvegn`` package, or to any other least squares optimization method that
    accepts residual and Jacobian functions.

    .. important::

        The initial parameters for :func:`solve_least_squares_gauss_newton` should be
        the concatenation of the parameters of the transformations in seq_transforms
        masked by seq_masks and ordered according to the order of the transformations.

        .. code-block:: python

            parameters = numpy.concatenate(
                [
                    seq_parameters[i][seq_masks[i]] for i in range(len(seq_transforms))
                ]
            )


    Parameters
    ----------
    seq_transforms : Sequence[Transform]
        A sequence of Transform objects to be optimized.

        .. important:

            The parameters of these transformations will be updated during
            the optimization process. Gives copies of the transformations
            to this function if you want to keep the original transformations unchanged.

    seq_chains : Sequence[Sequence[int]]
        A sequence of chains, where each chain is a sequence of indices corresponding to
        the transformations in seq_transforms that are part of that chain. The order of
        the indices in each chain defines the order of the transformations in the chain.

    seq_inputs : Sequence[ArrayLike]
        A sequence of input points for each chain, where each element is a numpy array
        of shape (n_points, input_dim) containing the input points for that chain.

    seq_outputs : Sequence[ArrayLike]
        A sequence of output points for each chain, where each element is a numpy array
        of shape (n_points, output_dim) containing the output points for that chain.

    seq_parameters : Optional[Sequence[ArrayLike]]
        A sequence of initial guess arrays for each transformation, where each element is
        a numpy array of shape (n_params,) containing the initial guess for the
        parameters of that transformation.
        If None, the initial parameters of the transformations will
        be used as the initial guess.

    seq_masks : Optional[Sequence[ArrayLike]]
        A sequence of mask arrays for each chain, where each element is a numpy array of
        shape (n_params,) containing boolean values indicating which parameters of the
        transformations in that chain are being optimized (True) and which are kept
        fixed (False). If None, all parameters of the transformations will be optimized.

    seq_kwargs : Sequence[Dict]
        A sequence of dictionaries containing additional keyword arguments to be passed to
        the _transform method of each transformation during the computation of the
        residuals and Jacobian. Each element in the sequence corresponds to a transformation
        in seq_transforms, and the dictionary contains the keyword arguments for that transformation.
        If None, no additional keyword arguments will be passed to the
        _transform method of the transformations.

    filter_nans : bool
        If True, the function will filter out any NaN or infinite values in the residuals and
        Jacobian by setting them to zero. This can help to prevent the optimization from
        diverging due to invalid values, but it may also affect the convergence of the
        optimization if there are many NaN or infinite values.

    sparse : bool, optional
        If True, the Jacobian is treated as a sparse matrix for the computation and assembly.
        Default is False.

    _save_length : int, optional
        The number of previous parameter sets, residuals, and Jacobians to save for quick retrieval
        if the same parameters are encountered again. This can help to speed up the optimization
        if the optimization process encounters the same parameters multiple times, but it also
        increases the memory usage. Default is 1, which means only the last set of parameters, residuals, and Jacobian is saved.

    Returns
    -------
    R_function : Callable
        A function that takes a parameter vector as input and returns the residuals vector.

    J_function : Callable
        A function that takes a parameter vector as input and returns the Jacobian matrix.

    """
    if not isinstance(seq_transforms, Sequence):
        raise TypeError(
            f"seq_transforms must be a sequence of Transform objects, got {type(seq_transforms)}"
        )
    if len(seq_transforms) == 0:
        raise ValueError(
            "seq_transforms must contain at least one Transform object, got an empty sequence."
        )
    if not all(isinstance(t, Transform) for t in seq_transforms):
        raise TypeError(
            f"All elements of seq_transforms must be instances of Transform, "
            f"got {[type(t) for t in seq_transforms]}"
        )
    n_transforms = len(seq_transforms)

    if not isinstance(seq_chains, Sequence):
        raise TypeError(
            f"seq_chains must be a sequence of sequences of integers, got {type(seq_chains)}"
        )
    if len(seq_chains) == 0:
        raise ValueError(
            "seq_chains must contain at least one chain, got an empty sequence."
        )
    if not all(isinstance(c, Sequence) for c in seq_chains):
        raise TypeError(
            f"All elements of seq_chains must be sequences of integers, "
            f"got {[type(c) for c in seq_chains]}"
        )
    if any(len(c) == 0 for c in seq_chains):
        raise ValueError(
            f"All chains in seq_chains must be non-empty, got {seq_chains}"
        )
    if not all(
        all(isinstance(i, Integral) and 0 <= i < len(seq_transforms) for i in c)
        for c in seq_chains
    ):
        raise ValueError(
            f"All elements of seq_chains must be sequences of valid indices corresponding "
            f"to the transformations in seq_transforms. Got seq_chains {seq_chains} and number of "
            f"transformations {len(seq_transforms)}."
        )
    if not all(len(c) > 0 for c in seq_chains):
        raise ValueError(
            f"All seq_chains must be non-empty. Got seq_chains {seq_chains}."
        )
    if not all(len(set(c)) == len(c) for c in seq_chains):
        raise ValueError(
            f"All seq_chains must not contain duplicate indices. Got seq_chains {seq_chains}."
        )
    n_chains = len(seq_chains)

    if not isinstance(seq_inputs, Sequence):
        raise TypeError(
            f"seq_inputs must be a sequence of arrays, got {type(seq_inputs)}"
        )
    if not len(seq_inputs) == n_chains:
        raise ValueError(
            f"seq_inputs must have the same length as seq_chains, got {len(seq_inputs)} "
            f"and {n_chains} respectively."
        )
    seq_inputs = [numpy.asarray(p, dtype=numpy.float64) for p in seq_inputs]

    if not isinstance(seq_outputs, Sequence):
        raise TypeError(
            f"seq_outputs must be a sequence of arrays, got {type(seq_outputs)}"
        )
    if not len(seq_outputs) == n_chains:
        raise ValueError(
            f"seq_outputs must have the same length as seq_chains, got {len(seq_outputs)} "
            f"and {n_chains} respectively."
        )
    seq_outputs = [numpy.asarray(p, dtype=numpy.float64) for p in seq_outputs]

    for i, (in_p, out_p) in enumerate(zip(seq_inputs, seq_outputs)):
        if in_p.ndim < 2 or out_p.ndim < 2:
            raise ValueError(
                f"Input and output points must have at least 2 dimensions, got "
                f"{in_p.ndim} and {out_p.ndim} dimensions respectively for chain {i}."
            )
        if in_p.shape[-1] != seq_transforms[seq_chains[i][0]].input_dim:
            raise ValueError(
                f"Last dimension of input points must be {seq_transforms[seq_chains[i][0]].input_dim}, "
                f"got {in_p.shape[-1]} for chain {i}."
            )
        if out_p.shape[-1] != seq_transforms[seq_chains[i][-1]].output_dim:
            raise ValueError(
                f"Last dimension of output points must be {seq_transforms[seq_chains[i][-1]].output_dim}, "
                f"got {out_p.shape[-1]} for chain {i}."
            )
        if in_p.shape[:-1] != out_p.shape[:-1]:
            raise ValueError(
                f"Input and output points must have the same structure, got {in_p.shape} "
                f"and {out_p.shape} respectively for chain {i}."
            )
        if in_p.shape[0] == 0:
            raise ValueError(
                f"Input and output points must have at least one point for chain {i}."
            )
        seq_inputs[i] = in_p.reshape(-1, seq_transforms[seq_chains[i][0]].input_dim)
        seq_outputs[i] = out_p.reshape(-1, seq_transforms[seq_chains[i][-1]].output_dim)

    if seq_parameters is None:
        seq_parameters = [None for _ in range(n_transforms)]
    if not isinstance(seq_parameters, Sequence):
        raise TypeError(
            f"seq_parameters must be a sequence of arrays or None, got {type(seq_parameters)}"
        )
    if not len(seq_parameters) == n_transforms:
        raise ValueError(
            f"seq_parameters must have the same length as transforms, got {len(seq_parameters)} and "
            f"{n_transforms} respectively."
        )
    for i, (g, t) in enumerate(zip(seq_parameters, seq_transforms)):
        if g is None and not t.is_set():
            raise ValueError(
                f"Initial guess for the parameters of transformation {i} is required "
                f"when the current parameters of the transformation are not set."
            )
        elif g is None and t.is_set():
            if t.parameters is None:
                g = numpy.zeros((0,), dtype=numpy.float64)
            else:
                g = t.parameters.copy()
        else:
            g = numpy.asarray(g, dtype=numpy.float64)
        if g.ndim != 1 or g.size != t.n_params:
            raise ValueError(
                f"Guess for transformation {i} must be a 1D array with {t.n_params} "
                f"parameters, got {g.ndim} dimensions and {g.size} parameters."
            )
        seq_parameters[i] = g

    if seq_masks is None:
        seq_masks = [None for _ in range(n_transforms)]
    if not isinstance(seq_masks, Sequence):
        raise TypeError(
            f"seq_masks must be a sequence of arrays or None, got {type(seq_masks)}"
        )
    if not len(seq_masks) == n_transforms:
        raise ValueError(
            f"seq_masks must have the same length as transforms, got {len(seq_masks)} and "
            f"{n_transforms} respectively."
        )
    for i, (m, t) in enumerate(zip(seq_masks, seq_transforms)):
        if m is None:
            m = numpy.ones(t.n_params, dtype=bool)
        else:
            m = numpy.asarray(m, dtype=bool)
        if m.ndim != 1 or m.size != t.n_params:
            raise ValueError(
                f"Mask for transformation {i} must be a 1D array with {t.n_params} "
                f"parameters, got {m.ndim} dimensions and {m.size} parameters."
            )
        seq_masks[i] = m

    if seq_kwargs is None:
        seq_kwargs = [None for _ in range(n_transforms)]
    if not isinstance(seq_kwargs, Sequence):
        raise TypeError(
            f"seq_kwargs must be a sequence of dictionaries or None, got "
            f"{type(seq_kwargs)}"
        )
    if not len(seq_kwargs) == n_transforms:
        raise ValueError(
            f"seq_kwargs must have the same length as transforms, got "
            f"{len(seq_kwargs)} and {n_transforms} respectively."
        )
    for i, tk in enumerate(seq_kwargs):
        if tk is None:
            tk = {}
        if not isinstance(tk, dict):
            raise TypeError(
                f"seq_kwargs for transformation {i} must be a dictionary or None, got {type(tk)}"
            )
        seq_kwargs[i] = tk

    if not isinstance(filter_nans, bool):
        raise TypeError(f"filter_nans must be a boolean, got {type(filter_nans)}")
    if not isinstance(sparse, bool):
        raise TypeError(f"sparse must be a boolean, got {type(sparse)}")
    if not isinstance(_save_length, Integral) or _save_length < 1:
        raise ValueError(f"_save_length must be a positive integer, got {_save_length}")

    # ------------- create the functions -------------
    seq_last_params = [None] * _save_length
    seq_last_res = [None] * _save_length
    seq_last_jac = [None] * _save_length

    n_transforms = len(seq_transforms)
    n_chains = len(seq_chains)

    T_n_reduced_parameters = [numpy.sum(m) for m in seq_masks]  # Nt
    T_start_rp = numpy.cumsum([0] + T_n_reduced_parameters[:-1])  # Nt
    T_end_rp = numpy.cumsum(T_n_reduced_parameters)  # Nt

    C_n_points = [p.shape[0] for p in seq_inputs]  # Nc
    C_output_dim = [p.shape[1] for p in seq_outputs]  # Nc
    C_n_equations = [n * o for n, o in zip(C_n_points, C_output_dim)]  # Nc
    C_mask = [numpy.concatenate([seq_masks[i] for i in c]) for c in seq_chains]  # Nc
    C_start_eq = numpy.cumsum([0] + C_n_equations[:-1])  # Nc
    C_end_eq = numpy.cumsum(C_n_equations)  # Nc
    C_local_offsets = [
        numpy.cumsum([0] + [T_n_reduced_parameters[it] for it in c[:-1]])
        for c in seq_chains
    ]

    C_tc = [TransformComposition([seq_transforms[it] for it in c]) for c in seq_chains]
    C_kwargs = [[seq_kwargs[it] for it in c] for c in seq_chains]

    def compute_func(params: numpy.ndarray) -> Tuple[numpy.ndarray, numpy.ndarray]:
        nonlocal seq_last_params, seq_last_res, seq_last_jac

        # Return the last computed residuals and Jacobian if already precomputed
        for i in range(_save_length):
            if seq_last_params[i] is not None and numpy.array_equal(
                params, seq_last_params[i]
            ):
                return seq_last_res[i], seq_last_jac[i]

        # Update the parameters of the transformations
        for it, transform in enumerate(seq_transforms):
            p = seq_parameters[it].copy()
            p[seq_masks[it]] = params[T_start_rp[it] : T_end_rp[it]]
            if transform.parameters is not None:
                transform.parameters = p

        # Compute the residuals and Jacobians for each chain
        R_full = numpy.empty((sum(C_n_equations),), dtype=numpy.float64)

        if sparse:
            J_full = scipy.sparse.lil_matrix(
                (sum(C_n_equations), sum(T_n_reduced_parameters))
            )
        else:
            J_full = numpy.zeros((sum(C_n_equations), sum(T_n_reduced_parameters)))

        for ic, chain in enumerate(seq_chains):
            tc = C_tc[ic]
            list_kwargs = C_kwargs[ic]
            transformed_points, _, jacobian_dp = tc._transform(
                seq_inputs[ic], dx=False, dp=True, list_kwargs=list_kwargs
            )  # shape (n_points, output_dim) and (n_points, output_dim, n_parameters)

            R = seq_outputs[ic] - transformed_points  # shape (n_points, output_dim)
            R_full[C_start_eq[ic] : C_end_eq[ic]] = (
                R.ravel()
            )  # shape (n_points * output_dim,)

            jacobian_dp = -jacobian_dp[
                :, :, C_mask[ic]
            ]  # shape (..., n_reduced_parameters)
            jacobian_dp = jacobian_dp.reshape(
                C_n_points[ic] * C_output_dim[ic], -1
            )  # shape (n_points * output_dim, n_reduced_parameters)

            local_offsets = C_local_offsets[ic]
            for index, it in enumerate(chain):
                local_start = local_offsets[index]
                local_end = local_start + T_n_reduced_parameters[it]

                J_full[
                    C_start_eq[ic] : C_end_eq[ic], T_start_rp[it] : T_end_rp[it]
                ] += jacobian_dp[:, local_start:local_end]

        # Filter NaN or infinite values in the residuals and Jacobian by setting them to zero

        if filter_nans:
            filter_mask_R = ~numpy.isfinite(R_full)
            if not sparse:
                filter_mask_J = ~numpy.isfinite(J_full).any(axis=1)
            if sparse:
                filter_mask_J = ~numpy.isfinite(J_full.toarray()).any(axis=1)

            filter_mask = filter_mask_R | filter_mask_J
            if numpy.all(filter_mask):
                raise ValueError(
                    "All residuals are NaN or infinite, filtering set empty matrix, optimization cannot proceed."
                )

            R_full[filter_mask] = 0.0
            J_full[filter_mask, :] = 0.0
            if numpy.any(filter_mask):
                print(
                    f"Warning: Filtered {numpy.sum(filter_mask)} out of {R_full.size} equations due to NaN or infinite values in the residuals or Jacobian."
                )

        R = R_full
        if sparse:
            J = J_full.tocsr()  # Convert to CSR for efficient arithmetic operations
        else:
            J = J_full  # Already a dense array

        # Save the computed residuals and Jacobian for future calls
        seq_last_params = [params.copy()] + seq_last_params[:-1]
        seq_last_res = [R.copy()] + seq_last_res[:-1]
        seq_last_jac = [J.copy()] + seq_last_jac[:-1]
        return R, J

    def residuals_func(params: numpy.ndarray) -> numpy.ndarray:
        res, _ = compute_func(params)
        return res

    def jacobian_func(params: numpy.ndarray) -> numpy.ndarray:
        _, jac = compute_func(params)
        return jac

    return residuals_func, jacobian_func
