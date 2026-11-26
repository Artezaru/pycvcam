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
from numbers import Real
import numpy
import scipy
import time

from ..core.transform import Transform
from ..core.transform_composition import TransformComposition


def _build_callback_least_squares(
    seq_transforms: Sequence[Transform],
    seq_masks: Sequence[numpy.ndarray],
    seq_guesses: Sequence[numpy.ndarray],
    max_iterations: int,
    max_time: int,
    return_history: bool,
) -> Tuple[Callable, Callable]:
    r"""
    Build a callback function for the least squares optimization to track the
    optimization process and implement stopping criteria for scipy.optimize.least_squares.

    Parameters
    ----------
    seq_transforms : Sequence[Transform]
        A sequence of Transform objects to be optimized. The parameters of these
        transformations will be updated during the optimization process.

    seq_masks : Sequence[numpy.ndarray]
        A sequence of mask arrays for each chain, where each element is a numpy array of
        shape (n_params,) containing boolean values indicating which parameters of the
        transformations in that chain are being optimized (True) and which are kept
        fixed (False).

    seq_guesses : Sequence[numpy.ndarray]
        A sequence of initial guess arrays for each transformation, where each element is
        a numpy array of shape (n_params,) containing the initial guess for the
        parameters of that transformation.

    max_iterations : int
        Stop criterion by the number of iterations. The optimization process is stopped
        when the number of iterations exceeds ``max_iterations``.

    max_time : int
        Stop criterion by the computation time of the optimization. The optimization
        process is stopped when the time since the start of the optimization exceeds
        ``max_time`` seconds.

    return_history : bool
        If True, the callback function will store the history of the optimization process
        in a list. Each entry in the list is a tuple containing the current parameters and
        the intermediate result from scipy.optimize.least_squares. The history can be
        retrieved using the get_history function returned by this function.

    Returns
    -------
    callback : Callable
        The callback function to be passed to scipy.optimize.least_squares. This function
        will be called at each iteration of the optimization process with the current
        intermediate result from scipy.optimize.least_squares.

    get_history : Callable
        A function that returns the history of the optimization process if return_history
        is True, or None if return_history is False.

    """
    n_transforms = len(seq_transforms)

    history = []
    count_call = 0
    start_time = time.time()

    def callback(intermediate_result: scipy.optimize.OptimizeResult) -> None:
        nonlocal history, start_time, count_call

        if return_history:
            parameters = []
            index = 0
            for i in range(n_transforms):
                p = seq_guesses[i].copy()
                p[seq_masks[i]] = intermediate_result.x[
                    index : index + numpy.sum(seq_masks[i])
                ]
                parameters.append(p)
                index += numpy.sum(seq_masks[i])

            parameters = tuple(parameters)  # len n_transforms, each shape (n_params,)
            history.append(parameters)

        if max_iterations is not None and count_call > max_iterations:
            raise StopIteration(
                f"Maximum number of iterations {max_iterations} exceeded"
            )
        if max_time is not None and (time.time() - start_time) > max_time:
            raise StopIteration(f"Maximum time of {max_time} seconds exceeded")

        count_call += 1

    def get_history() -> Optional[list]:
        nonlocal history
        return history if return_history else None

    return callback, get_history


def _build_residual_jacobian_functions(
    seq_transforms: Sequence[Transform],
    seq_chains: Sequence[Sequence[int]],
    seq_inputs: Sequence[numpy.ndarray],
    seq_outputs: Sequence[numpy.ndarray],
    seq_masks: Sequence[numpy.ndarray],
    seq_guesses: Sequence[numpy.ndarray],
    seq_transform_kwargs: Sequence[Dict],
    filter_nans: bool,
    _sparse: bool = False,
    _save_length: int = 1,
) -> Tuple[Callable, Callable]:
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


    Parameters
    ----------
    seq_transforms : Sequence[Transform]
        A sequence of Transform objects to be optimized. The parameters of these
        transformations will be updated during the optimization process.

    seq_chains : Sequence[Sequence[int]]
        A sequence of chains, where each chain is a sequence of indices corresponding to
        the transformations in seq_transforms that are part of that chain. The order of
        the indices in each chain defines the order of the transformations in the chain.

    seq_inputs : Sequence[numpy.ndarray]
        A sequence of input points for each chain, where each element is a numpy array
        of shape (n_points, input_dim) containing the input points for that chain.

    seq_outputs : Sequence[numpy.ndarray]
        A sequence of output points for each chain, where each element is a numpy array
        of shape (n_points, output_dim) containing the output points for that chain.

    seq_masks : Sequence[numpy.ndarray]
        A sequence of mask arrays for each chain, where each element is a numpy array of
        shape (n_params,) containing boolean values indicating which parameters of the
        transformations in that chain are being optimized (True) and which are kept
        fixed (False).

    seq_guesses : Sequence[numpy.ndarray]
        A sequence of initial guess arrays for each transformation, where each element is
        a numpy array of shape (n_params,) containing the initial guess for the
        parameters of that transformation.

    seq_transform_kwargs : Sequence[Dict]
        A sequence of dictionaries containing additional keyword arguments to be passed to
        the _transform method of each transformation during the computation of the
        residuals and Jacobian. Each element in the sequence corresponds to a transformation
        in seq_transforms, and the dictionary contains the keyword arguments for that transformation.

    filter_nans : bool
        If True, the function will filter out any NaN or infinite values in the residuals and
        Jacobian by setting them to zero. This can help to prevent the optimization from
        diverging due to invalid values, but it may also affect the convergence of the
        optimization if there are many NaN or infinite values.

    _sparse : bool, optional
        If True, the Jacobian is treated as a sparse matrix for the computation and assembly.
        Default is False.

    _save_length : int, optional
        The number of previous parameter sets, residuals, and Jacobians to save for quick retrieval
        if the same parameters are encountered again. This can help to speed up the optimization
        if the optimization process encounters the same parameters multiple times, but it also
        increases the memory usage. Default is 1, which means only the last set of parameters, residuals, and Jacobian is saved.

    Returns
    -------
    residuals_func : Callable
        A function that takes a parameter vector as input and returns the residuals vector.

    jacobian_func : Callable
        A function that takes a parameter vector as input and returns the Jacobian matrix.

    """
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
    C_kwargs = [[seq_transform_kwargs[it] for it in c] for c in seq_chains]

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
            p = seq_guesses[it].copy()
            p[seq_masks[it]] = params[T_start_rp[it] : T_end_rp[it]]
            if transform.parameters is not None:
                transform.parameters = p

        # Compute the residuals and Jacobians for each chain
        R_full = numpy.empty((sum(C_n_equations),), dtype=numpy.float64)

        if _sparse:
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
            if not _sparse:
                filter_mask_J = ~numpy.isfinite(J_full).any(axis=1)
            if _sparse:
                filter_mask_J = ~numpy.isfinite(J_full.toarray()).any(axis=1)

            filter_mask = filter_mask_R | filter_mask_J
            if numpy.all(filter_mask):
                raise ValueError(
                    "All residuals are NaN or infinite, filtering set empty matrix, optimization cannot proceed."
                )

            R_full[filter_mask] = 0.0
            J_full[filter_mask, :] = 0.0
            print(
                f"Warning: Filtered {numpy.sum(filter_mask)} out of {R_full.size} equations due to NaN or infinite values in the residuals or Jacobian."
            )

        R = R_full
        if _sparse:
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


def _solve_optimize_chains_trf_scipy(
    seq_transforms: Sequence[Transform],
    seq_chains: Sequence[Sequence[int]],
    seq_inputs: Sequence[numpy.ndarray],
    seq_outputs: Sequence[numpy.ndarray],
    seq_masks: Sequence[numpy.ndarray],
    seq_guesses: Sequence[numpy.ndarray],
    seq_bounds: Sequence[Tuple[numpy.ndarray, numpy.ndarray]],
    seq_scales: Sequence[numpy.ndarray],
    seq_transform_kwargs: Sequence[Dict],
    max_iterations: Optional[int],
    max_time: Optional[int],
    ftol: Optional[Real],
    xtol: Optional[Real],
    gtol: Optional[Real],
    loss: Optional[str],
    filter_nans: bool,
    verbose_level: int,
    return_result: bool,
    return_history: bool,
    _pretext: Optional[str] = None,
    _sparse: bool = False,
) -> Tuple[numpy.ndarray]:
    r"""
    Optimize the parameters of a set of transformations organized in chains using
    the least squares optimization method from Scipy with the Trust Region Reflective
    algorithm.


    Parameters
    ----------
    seq_transforms : Sequence[Transform]
        A sequence of Transform objects to be optimized. The parameters of these
        transformations will be updated during the optimization process.

    seq_chains : Sequence[Sequence[int]]
        A sequence of chains, where each chain is a sequence of indices corresponding to
        the transformations in seq_transforms that are part of that chain. The order of
        the indices in each chain defines the order of the transformations in the chain.

    seq_inputs : Sequence[numpy.ndarray]
        A sequence of input points for each chain, where each element is a numpy array
        of shape (n_points, input_dim) containing the input points for that chain.

    seq_outputs : Sequence[numpy.ndarray]
        A sequence of output points for each chain, where each element is a numpy array
        of shape (n_points, output_dim) containing the output points for that chain.

    seq_masks : Sequence[numpy.ndarray]
        A sequence of mask arrays for each chain, where each element is a numpy array of
        shape (n_params,) containing boolean values indicating which parameters of the
        transformations in that chain are being optimized (True) and which are kept
        fixed (False).

    seq_guesses : Sequence[numpy.ndarray]
        A sequence of initial guess arrays for each transformation, where each element is
        a numpy array of shape (n_params,) containing the initial guess for the
        parameters of that transformation.

    seq_bounds : Sequence[Tuple[numpy.ndarray, numpy.ndarray]]
        A sequence of tuples containing the lower and upper bounds for the parameters of
        each transformation, where each tuple contains two numpy arrays of shape (n_params,)
        representing the lower and upper bounds for the parameters of that transformation.

    seq_scales : Sequence[numpy.ndarray]
        A sequence of scale arrays for each transformation, where each element is a numpy
        array of shape (n_params,) containing the scale for the parameters of that
        transformation. The scale is used to normalize the parameters during the optimization
        process, which can help to improve the convergence of the optimization.

    seq_transform_kwargs : Sequence[Dict]
        A sequence of dictionaries containing additional keyword arguments to be passed to
        the _transform method of each transformation during the computation of the
        residuals and Jacobian. Each element in the sequence corresponds to a transformation
        in seq_transforms, and the dictionary contains the keyword arguments for that transformation.

    max_iterations : Optional[int]
        The maximum number of iterations for the optimization process. If None, there is
        no limit on the number of iterations.

    max_time : Optional[int]
        The maximum time in seconds for the optimization process. If None, there is no
        time limit for the optimization.

    ftol : Optional[Real]
        The tolerance for the cost function value to declare convergence. The optimization
        will stop when the cost function value changes less than ftol between iterations.

    xtol : Optional[Real]
        The tolerance for the parameters to declare convergence. The optimization will stop
        when the change in the parameters is less than xtol between iterations.

    gtol : Optional[Real]
        The tolerance for the gradient to declare convergence. The optimization will stop
        when the norm of the gradient is less than gtol.

    loss : Optional[str]
        The loss function to be used for robust optimization. If None, the standard least
        squares loss is used. Possible values include 'linear', 'soft_l1', 'huber', 'cauchy',
        and 'arctan'.

    filter_nans : bool
        If True, the function will filter out any NaN or infinite values in the residuals and
        Jacobian by setting them to zero. This can help to prevent the optimization from
        diverging due to invalid values, but it may also affect the convergence of the
        optimization if there are many NaN or infinite values.

    verbose_level : int
        The level of verbosity for the optimization process. Higher values will print more
        detailed information about the optimization process, including the cost function value,
        parameter values, and convergence status at each iteration.

    return_result : bool
        If True, the function will return the full result object from scipy.optimize.least_squares,
        which includes information about the optimization process, such as the optimized parameters,
        cost function value, number of iterations, and convergence status. If False, only the
        optimized parameters will be returned.

    return_history : bool
        If True, the function will return a history of the optimization process, which
        is a list of tuples containing the parameters and intermediate results at each
        iteration. If False, no history will be returned.

    _pretext : Optional[str], optional
        A pretext to display before the optimization process starts. This can be used to provide
        context or information about the optimization process that is about to begin.
        Default is None, which means no pretext is displayed.

    _sparse : bool, optional
        If True, the Jacobian matrix will be treated as a sparse matrix for the optimization process.
        This can be beneficial for large problems where the Jacobian is sparse, as it can reduce
        memory usage and improve computational efficiency. Default is False, which means the Jacobian
        will be treated as a dense matrix.

    Returns
    -------
    Tuple[numpy.ndarray]
        The optimized parameters of the transformations, where each element in the tuple
        corresponds to a transformation in seq_transforms, and is a numpy array of
        shape (n_params,) containing the optimized parameters for that transformation.

    scipy.optimize.OptimizeResult (optional)
        If return_result is True, the full result object from scipy.optimize.least_squares is also returned,
        which includes information about the optimization process, such as the optimized parameters,
        cost function value, number of iterations, and convergence status.

    Sequence[Tuple[numpy.ndarray]] (optional)
        If return_history is True, a history of the optimization process is also returned, which is
        a list of tuples containing the parameters and intermediate results at each iteration.

    """
    n_transforms = len(seq_transforms)
    n_chains = len(seq_chains)

    if n_transforms == 0:
        raise ValueError("No transformations to optimize.")
    if n_chains == 0:
        raise ValueError("No chains to optimize.")

    params_initial = numpy.concatenate(
        [seq_guesses[i][seq_masks[i]] for i in range(n_transforms)]
    )  # shape (sum(n_reduced_parameters),)
    params_bounds = numpy.concatenate(
        [seq_bounds[i][:, seq_masks[i]] for i in range(n_transforms)], axis=1
    )  # shape (2, sum(n_reduced_parameters))
    params_scales = numpy.concatenate(
        [seq_scales[i][seq_masks[i]] for i in range(n_transforms)]
    )  # shape (sum(n_reduced_parameters),)

    func_R, func_J = _build_residual_jacobian_functions(
        seq_transforms=seq_transforms,
        seq_chains=seq_chains,
        seq_inputs=seq_inputs,
        seq_outputs=seq_outputs,
        seq_masks=seq_masks,
        seq_guesses=seq_guesses,
        seq_transform_kwargs=seq_transform_kwargs,
        filter_nans=filter_nans,
        _sparse=_sparse,
    )

    callback, get_history = _build_callback_least_squares(
        seq_transforms=seq_transforms,
        seq_masks=seq_masks,
        seq_guesses=seq_guesses,
        return_history=return_history,
        max_iterations=max_iterations,
        max_time=max_time,
    )

    # Run the least squares optimization
    result = scipy.optimize.least_squares(
        fun=func_R,
        x0=params_initial,
        jac=func_J,
        bounds=params_bounds,
        x_scale=params_scales,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        verbose=min(verbose_level, 2),
        method="trf",  # Trust Region Reflective algorithm
        loss=loss,
        callback=callback,
    )

    parameters = []
    index = 0
    for i in range(n_transforms):
        p = seq_guesses[i].copy()
        p[seq_masks[i]] = result.x[index : index + numpy.sum(seq_masks[i])]
        parameters.append(p)
        index += numpy.sum(seq_masks[i])
    parameters = tuple(parameters)  # len n_transforms, each shape (n_params,)

    if return_result and return_history:
        return parameters, result, get_history()
    elif return_result:
        return parameters, result
    elif return_history:
        return parameters, get_history()
    else:
        return parameters


def _solve_optimize_chains_lm_scipy(
    seq_transforms: Sequence[Transform],
    seq_chains: Sequence[Sequence[int]],
    seq_inputs: Sequence[numpy.ndarray],
    seq_outputs: Sequence[numpy.ndarray],
    seq_masks: Sequence[numpy.ndarray],
    seq_guesses: Sequence[numpy.ndarray],
    seq_transform_kwargs: Sequence[Dict],
    max_iterations: Optional[int],
    ftol: Optional[Real],
    xtol: Optional[Real],
    gtol: Optional[Real],
    loss: Optional[str],
    filter_nans: bool,
    verbose_level: int,
    return_result: bool,
    _pretext: Optional[str] = None,
) -> Tuple[numpy.ndarray]:
    r"""
    Optimize the parameters of a set of transformations organized in chains using
    the least squares optimization method from Scipy with the Levenberg-Marquardt algorithm.

    .. note::

        The Levenberg-Marquardt algorithm does not support callback functions, so the
        ``max_iterations`` directly refers to the maximum calls to the residuals function.

        Furthermore, no history of the optimization process can be returned, as there
        is no callback function to store the intermediate results at each iteration.


    Parameters
    ----------
    seq_transforms : Sequence[Transform]
        A sequence of Transform objects to be optimized. The parameters of these
        transformations will be updated during the optimization process.

    seq_chains : Sequence[Sequence[int]]
        A sequence of chains, where each chain is a sequence of indices corresponding to
        the transformations in seq_transforms that are part of that chain. The order of
        the indices in each chain defines the order of the transformations in the chain.

    seq_inputs : Sequence[numpy.ndarray]
        A sequence of input points for each chain, where each element is a numpy array
        of shape (n_points, input_dim) containing the input points for that chain.

    seq_outputs : Sequence[numpy.ndarray]
        A sequence of output points for each chain, where each element is a numpy array
        of shape (n_points, output_dim) containing the output points for that chain.

    seq_masks : Sequence[numpy.ndarray]
        A sequence of mask arrays for each chain, where each element is a numpy array of
        shape (n_params,) containing boolean values indicating which parameters of the
        transformations in that chain are being optimized (True) and which are kept
        fixed (False).

    seq_guesses : Sequence[numpy.ndarray]
        A sequence of initial guess arrays for each transformation, where each element is
        a numpy array of shape (n_params,) containing the initial guess for the
        parameters of that transformation.

    seq_transform_kwargs : Sequence[Dict]
        A sequence of dictionaries containing additional keyword arguments to be passed to
        the _transform method of each transformation during the computation of the
        residuals and Jacobian. Each element in the sequence corresponds to a transformation
        in seq_transforms, and the dictionary contains the keyword arguments for that transformation.

    max_iterations : Optional[int]
        The maximum number of iterations for the optimization process. If None, there is
        no limit on the number of iterations.

    ftol : Optional[Real]
        The tolerance for the cost function value to declare convergence. The optimization
        will stop when the cost function value changes less than ftol between iterations.

    xtol : Optional[Real]
        The tolerance for the parameters to declare convergence. The optimization will stop
        when the change in the parameters is less than xtol between iterations.

    gtol : Optional[Real]
        The tolerance for the gradient to declare convergence. The optimization will stop
        when the norm of the gradient is less than gtol.

    loss : Optional[str]
        The loss function to be used for robust optimization. If None, the standard least
        squares loss is used. Possible values include 'linear', 'soft_l1', 'huber', 'cauchy',
        and 'arctan'.

    filter_nans : bool
        If True, the function will filter out any NaN or infinite values in the residuals and
        Jacobian by setting them to zero. This can help to prevent the optimization from
        diverging due to invalid values, but it may also affect the convergence of the
        optimization if there are many NaN or infinite values.

    verbose_level : int
        The level of verbosity for the optimization process. Higher values will print more
        detailed information about the optimization process, including the cost function value,
        parameter values, and convergence status at each iteration.

    return_result : bool
        If True, the function will return the full result object from scipy.optimize.least_squares,
        which includes information about the optimization process, such as the optimized parameters,
        cost function value, number of iterations, and convergence status. If False, only the
        optimized parameters will be returned.

    _pretext : Optional[str], optional
        A pretext to display before the optimization process starts. This can be used to provide
        context or information about the optimization process that is about to begin.
        Default is None, which means no pretext is displayed.


    Returns
    -------
    Tuple[numpy.ndarray]
        The optimized parameters of the transformations, where each element in the tuple
        corresponds to a transformation in seq_transforms, and is a numpy array of
        shape (n_params,) containing the optimized parameters for that transformation.

    scipy.optimize.OptimizeResult (optional)
        If return_result is True, the full result object from scipy.optimize.least_squares is also returned,
        which includes information about the optimization process, such as the optimized parameters,
        cost function value, number of iterations, and convergence status.

    """
    n_transforms = len(seq_transforms)
    n_chains = len(seq_chains)

    if n_transforms == 0:
        raise ValueError("No transformations to optimize.")
    if n_chains == 0:
        raise ValueError("No chains to optimize.")

    params_initial = numpy.concatenate(
        [seq_guesses[i][seq_masks[i]] for i in range(n_transforms)]
    )  # shape (sum(n_reduced_parameters),)

    func_R, func_J = _build_residual_jacobian_functions(
        seq_transforms=seq_transforms,
        seq_chains=seq_chains,
        seq_inputs=seq_inputs,
        seq_outputs=seq_outputs,
        seq_masks=seq_masks,
        seq_guesses=seq_guesses,
        seq_transform_kwargs=seq_transform_kwargs,
        filter_nans=filter_nans,
        _sparse=False,
    )

    # Run the least squares optimization
    result = scipy.optimize.least_squares(
        fun=func_R,
        x0=params_initial,
        max_nfev=max_iterations,
        jac=func_J,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        verbose=min(verbose_level, 2),
        method="lm",  # Levenberg-Marquardt algorithm
        loss=loss,
    )

    parameters = []
    index = 0
    for i in range(n_transforms):
        p = seq_guesses[i].copy()
        p[seq_masks[i]] = result.x[index : index + numpy.sum(seq_masks[i])]
        parameters.append(p)
        index += numpy.sum(seq_masks[i])
    parameters = tuple(parameters)  # len n_transforms, each shape (n_params,)

    if return_result:
        return parameters, result
    else:
        return parameters


def _solve_optimize_chains_gauss_newton(
    seq_transforms: Sequence[Transform],
    seq_chains: Sequence[Sequence[int]],
    seq_inputs: Sequence[numpy.ndarray],
    seq_outputs: Sequence[numpy.ndarray],
    seq_masks: Sequence[numpy.ndarray],
    seq_guesses: Sequence[numpy.ndarray],
    seq_transform_kwargs: Sequence[Dict],
    max_iterations: Optional[int],
    max_time: Optional[int],
    ftol: Optional[Real],
    xtol: Optional[Real],
    gtol: Optional[Real],
    filter_nans: bool,
    verbose_level: int,
    return_history: bool,
    _pretext: Optional[str] = None,
    _sparse: bool = False,
) -> Tuple[numpy.ndarray]:
    r"""
    Optimize the parameters of a set of transformations organized in chains using
    the Gauss-Newton optimization method.

    .. note::

        This method does not implement bounds or scaling of the parameters,
        and does not provide a robust optimization process for handling
        non-linear problems, which can lead to divergence or convergence to local minima.

    The optimization is performed by minimizing the residuals between the transformed
    input points and the output points for each chain solving iteratively a linearized
    version of the problem at each iteration.

    Lets consider a set of input points :math:`\vec{X}_I` with shape (..., input_dim)
    and a set of output points :math:`\vec{X}_O` with shape (..., output_dim).
    We search :math:`\lambda = \lambda_0 + \delta \lambda` such that:

    .. math::

        \vec{X}_O = \text{Transform}(\vec{X}_I, \lambda) = T(\vec{X}_I, \lambda_0 + \delta \lambda)

    .. note::

        The current parameters of the transformation are not directly modified.

    We have:

    .. math::

        \nabla_{\lambda} T (\vec{X}_I, \lambda_0) \delta \lambda = \vec{X}_O - T(\vec{X}_I, \lambda_0)

    The corrections are computed using the following equations:

    .. math::

        J^{T} J \delta \lambda = - J^{T} R

    Where math:`R = \vec{X}_O - T(\vec{X}_I, \lambda_0)` is the residual vector and
    :math:`J` the jacobian of the residuals such as:

    .. math::

        J = \nabla_{\lambda} R = - \nabla_{\lambda} T (\vec{X}_I, \lambda_0)

    Then the parameters are updated as follows:

    .. math::

        \lambda = \lambda_0 + \delta \lambda

    .. math::

        \delta \lambda = - (J^{T} J)^{-1} J^{T} R

    The function allows to add a regularization term to the normal
    equations to improve the convergence of the optimization such as:

    .. math::

        (J^{T} J + \alpha J_{reg}^{T} J_{reg}) \delta \lambda = - J^{T} R - \alpha J_{reg}^{T} R_{reg}

    Where :math:`\alpha` is the regularization parameter, :math:`J_{reg}` is the jacobian
    of the regularization residual vector :math:`R_{reg}` with respect to the parameters,
    and :math:`R_{reg}` is the regularization residual vector.

    Then the system of equations is solved for :math:`\delta \lambda` and the parameters are updated as follows:

    .. math::

        M \delta \lambda = b \rightarrow \delta \lambda = M^{-1} b

    .. note::

        ``func_Rreg`` and ``func_Jreg`` functions should be designed
        to take the concatenated parameters of all the transformations (masked parameters)
        as input, and return the regularization residual vector and Jacobian matrix for
        the entire set of parameters, respectively.


    Parameters
    ----------
    seq_transforms : Sequence[Transform]
        A sequence of Transform objects to be optimized. The parameters of these
        transformations will be updated during the optimization process.

    seq_chains : Sequence[Sequence[int]]
        A sequence of chains, where each chain is a sequence of indices corresponding to
        the transformations in seq_transforms that are part of that chain. The order of
        the indices in each chain defines the order of the transformations in the chain.

    seq_inputs : Sequence[numpy.ndarray]
        A sequence of input points for each chain, where each element is a numpy array
        of shape (n_points, input_dim) containing the input points for that chain.

    seq_outputs : Sequence[numpy.ndarray]
        A sequence of output points for each chain, where each element is a numpy array
        of shape (n_points, output_dim) containing the output points for that chain.

    seq_masks : Sequence[numpy.ndarray]
        A sequence of mask arrays for each chain, where each element is a numpy array of
        shape (n_params,) containing boolean values indicating which parameters of the
        transformations in that chain are being optimized (True) and which are kept
        fixed (False).

    seq_guesses : Sequence[numpy.ndarray]
        A sequence of initial guess arrays for each transformation, where each element is
        a numpy array of shape (n_params,) containing the initial guess for the
        parameters of that transformation.

    seq_transform_kwargs : Sequence[Dict]
        A sequence of dictionaries containing additional keyword arguments to be passed to
        the _transform method of each transformation during the computation of the
        residuals and Jacobian. Each element in the sequence corresponds to a transformation
        in seq_transforms, and the dictionary contains the keyword arguments for that transformation.

    max_iterations : Optional[int]
        The maximum number of iterations for the optimization process. If None, there is
        no limit on the number of iterations.

    max_time : Optional[int]
        The maximum time in seconds for the optimization process. If None, there is no
        time limit for the optimization.

    ftol : Optional[Real]
        The tolerance for the cost function value to declare convergence. The optimization
        will stop when the cost function value changes less than ftol between iterations.

    xtol : Optional[Real]
        The tolerance for the parameters to declare convergence. The optimization will stop
        when the change in the parameters is less than xtol between iterations.

    gtol : Optional[Real]
        The tolerance for the gradient to declare convergence. The optimization will stop
        when the norm of the gradient is less than gtol.

    filter_nans : bool
        If True, the function will filter out any NaN or infinite values in the residuals and
        Jacobian by setting them to zero. This can help to prevent the optimization from
        diverging due to invalid values, but it may also affect the convergence of the
        optimization if there are many NaN or infinite values.

    verbose_level : int
        The level of verbosity for the optimization process. Higher values will print more
        detailed information about the optimization process, including the cost function value,
        parameter values, and convergence status at each iteration.

    return_history : bool, optional
        If True, the function will return a history of the optimization process, which
        is a list of tuples containing the parameters and intermediate results at each
        iteration. If False, no history will be returned.
        Default is False, which means no history is returned.

    _pretext : Optional[str], optional
        A pretext to display before the optimization process starts. This can be used to provide
        context or information about the optimization process that is about to begin.
        Default is None, which means no pretext is displayed.

    _sparse : bool, optional
        If True, the Jacobian matrix will be treated as a sparse matrix for the optimization process.
        This can be beneficial for large problems where the Jacobian is sparse, as it can reduce
        memory usage and improve computational efficiency. Default is False, which means the Jacobian
        will be treated as a dense matrix.


    Returns
    -------
    parameters : Tuple[numpy.ndarray]
        The optimized parameters of the transformations, where each element in the tuple
        corresponds to a transformation in seq_transforms, and is a numpy array of
        shape (n_params,) containing the optimized parameters for that transformation.

    history : Optional[Sequence[Tuple[numpy.ndarray]]]
        If return_history is True, a history of the optimization process is also returned, which is
        a list of tuples containing the parameters and intermediate results at each iteration.
        If return_history is False, this will be None.


    Additional Parameters
    ---------------------
    learn_factor : Optional[Real]
        A scalar factor to be applied to the parameter updates at each iteration.
        This can be used to control the step size of the optimization process,
        which can help to improve the convergence of the optimization. This
        parameter is ignored if ``max_update_norm`` is provided,
        as the step size will be controlled by the maximum update norm instead.
        Default is None, which means no learning factor is applied and the full
        parameter updates are used at each iteration.

    max_update_norm : Optional[Real]
        The maximum norm of the parameter updates at each iteration.
        If the step norm exceeds this value, the updates will be scaled down to
        have a norm equal to max_update_norm.
        Default is None, which means no maximum update norm is applied and the full
        parameter updates are used at each iteration regardless of their norm.

    """
    n_transforms = len(seq_transforms)
    n_chains = len(seq_chains)

    if n_transforms == 0:
        raise ValueError("No transformations to optimize.")
    if n_chains == 0:
        raise ValueError("No chains to optimize.")

    params_initial = numpy.concatenate(
        [seq_guesses[i][seq_masks[i]] for i in range(n_transforms)]
    )  # shape (sum(n_reduced_parameters),)

    func_R, func_J = _build_residual_jacobian_functions(
        seq_transforms=seq_transforms,
        seq_chains=seq_chains,
        seq_inputs=seq_inputs,
        seq_outputs=seq_outputs,
        seq_masks=seq_masks,
        seq_guesses=seq_guesses,
        seq_transform_kwargs=seq_transform_kwargs,
        filter_nans=filter_nans,
        _sparse=_sparse,
    )

    # Run the least squares optimization with Gauss-Newton method
    start_time = time.time()
    params = params_initial.copy()
    iteration = 0
    R = None
    J = None
    Rreg = None
    Jreg = None
    b = None
    M = None
    cost = None
    optimality = None
    last_optimality = None
    history = [] if return_history else None
    end = False

    if verbose_level >= 2:
        details = f"\nCost = 0.5 * ||R||^2  \nStep Norm = learn_factor * ||delta|| \nOptimality = ||J^T R + reg_factor * Jreg^T Rreg||_inf\n"
        header = f" {'Iteration':^10}   {'Cost':^10}   {'Cost reduction':^15}   {'Step norm':^10}   {'Optimality':^10}"
        print(details)
        print(header)

    while not end:

        if R is None or J is None:
            R, J = func_R(params), func_J(params)

        if b is None:
            b = -J.T @ R  # warning (-) signa as J = dR/dp
        if M is None:
            M = J.T @ J

        if not _sparse:
            delta = numpy.linalg.solve(M, b)
        else:
            delta = scipy.sparse.linalg.spsolve(M, b)

        params = params + delta

        if cost is None:
            cost = 0.5 * numpy.dot(R, R)
        last_cost = cost

        if optimality is None:
            optimality = numpy.linalg.norm(b, ord=numpy.inf)
        last_optimality = optimality

        R, J, Rreg, Jreg, b, M, cost, res_cost, reg_cost, optimality = tuple(
            [None] * 10
        )

        if verbose_level >= 2 and iteration == 0:
            print(
                f" {iteration:^10}   {last_cost:^10.3e}   {'':^15}   {'':^10}   {last_optimality:^10.3e}"
            )

        if verbose_level >= 2 or ftol is not None:
            R, J = func_R(params), func_J(params)
            cost = 0.5 * numpy.dot(R, R)
            cost_reduction = last_cost - cost

        if verbose_level >= 2 or gtol is not None:
            if R is None or J is None:
                R, J = func_R(params), func_J(params)
            b = -J.T @ R
            optimality = numpy.linalg.norm(b, ord=numpy.inf)

        if verbose_level >= 2 or xtol is not None:
            step_norm = numpy.linalg.norm(delta)
            norm = numpy.linalg.norm(params)

        if verbose_level >= 2:
            print(
                f" {iteration+1:^10}   {cost:^10.3e}   {cost_reduction:^15.3e}   {step_norm:^10.3e}   {optimality:^10.3e}"
            )

        if return_history:
            parameters = []
            index = 0
            for i in range(n_transforms):
                p = seq_guesses[i].copy()
                p[seq_masks[i]] = params[index : index + numpy.sum(seq_masks[i])]
                parameters.append(p)
                index += numpy.sum(seq_masks[i])

            parameters = tuple(parameters)  # len n_transforms, each shape (n_params,)
            history.append(parameters)

        if ftol is not None:
            if cost_reduction < ftol * cost and cost_reduction >= 0:
                if verbose_level >= 1:
                    print(
                        f"Cost reduction {cost_reduction:.3e} is less than ftol * cost {ftol * cost:.3e}, stopping optimization."
                    )
                end = True

        if xtol is not None:
            if step_norm < xtol * (xtol + norm):
                if verbose_level >= 1:
                    print(
                        f"Step norm {step_norm:.3e} is less than xtol * (xtol + norm) {xtol * (xtol + norm):.3e}, stopping optimization."
                    )
                end = True

        if gtol is not None:
            if optimality < gtol:
                if verbose_level >= 1:
                    print(
                        f"Optimality {optimality:.3e} is less than gtol {gtol:.3e}, stopping optimization."
                    )
                end = True

        if max_iterations is not None and iteration >= max_iterations - 1:
            if verbose_level >= 1:
                print(
                    f"Maximum number of iterations {max_iterations} reached, stopping optimization."
                )
            end = True
        elif max_time is not None and (time.time() - start_time) > max_time:
            if verbose_level >= 1:
                print(
                    f"Maximum time of {max_time} seconds exceeded, stopping optimization."
                )
            end = True

        iteration += 1

    parameters = []
    index = 0
    for i in range(n_transforms):
        p = seq_guesses[i].copy()
        p[seq_masks[i]] = params[index : index + numpy.sum(seq_masks[i])]
        parameters.append(p)
        index += numpy.sum(seq_masks[i])
    parameters = tuple(parameters)  # len n_transforms, each shape (n_params,)

    if return_history:
        return parameters, history
    return parameters
