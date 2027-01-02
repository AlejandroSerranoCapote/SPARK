"""
Headless symbolic ODE kinetic model compiler for SPARK.

Compiles arbitrary linear and non-linear rate-equation scripts (e.g.
``dN/dt = -k1*N - gamma*N^2``) into a :class:`spark.core.models.KMatrixModel`
with zero PyQt5 / GUI dependencies.

* Linear homogeneous systems with real eigenvalues are evaluated analytically
  via matrix diagonalization and ``erfcx``-stabilized Gaussian IRF convolution.
* Non-linear systems, inhomogeneous systems, explicit ``t``/``G`` systems, or
  linear systems with complex eigenvalues are evaluated numerically via stiff
  ``BDF`` (with analytical SymPy Jacobian) and automatic ``Radau -> RK45`` fallback.
"""

import re
import types
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from spark.core.models import KMatrixModel
from spark.core.fitting.fit import convolved_exp_vectorized, get_coherent_artifact


_SAFE_MATH_FUNCS = {
    'exp': sp.exp, 'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
    'sqrt': sp.sqrt, 'log': sp.log, 'ln': sp.log, 'abs': sp.Abs, 'Abs': sp.Abs,
    'tanh': sp.tanh, 'sinh': sp.sinh, 'cosh': sp.cosh, 'pi': sp.pi,
}


def parse_ode_lines(script_text):
    """
    Parses ODE lines accepting both ``d[State]/dt = ...`` and ``dState/dt = ...``.

    Returns
    -------
    tuple
        ``(equations_dict, error_message_or_None)``
    """
    equations = {}
    for line_idx, raw_line in enumerate(script_text.split('\n')):
        line = raw_line.split('#')[0].strip()
        if not line:
            continue
        match = re.match(r'^d\[([^\]]+)\]/dt\s*=\s*(.+)$', line)
        if not match:
            match = re.match(r'^d([A-Za-z_][A-Za-z0-9_]*)/dt\s*=\s*(.+)$', line)
        if not match:
            return {}, (
                f"Line {line_idx + 1} is invalid:\n{line}\n"
                "Use format: d[State]/dt = expression (or dState/dt = expression)"
            )
        state = match.group(1).strip()
        rhs = match.group(2).strip()
        equations[state] = rhs
    return equations, None


def sympify_system(equations):
    """
    Safely converts an ``equations`` dict into SymPy expressions without colliding
    with SymPy built-ins (``S``, ``N``, ``I``, ``E``, ``O``, ``Q``, ``gamma``, ``beta``)
    or special characters in state names (e.g. ``S1*``).

    Returns
    -------
    tuple
        ``(states_list, state_syms, t_sym, G_sym, rhs_exprs, params_syms)``
    """
    states_list = list(equations.keys())
    t_sym = sp.Symbol('t')
    G_sym = sp.Symbol('G')

    state_to_safe = {}
    state_syms = []
    local_dict = dict(_SAFE_MATH_FUNCS)
    local_dict['t'] = t_sym
    local_dict['G'] = G_sym

    for idx, sname in enumerate(states_list):
        if re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', sname):
            sym = sp.Symbol(sname)
            state_to_safe[sname] = sname
            local_dict[sname] = sym
        else:
            safe_name = f"__STATE_{idx}__"
            sym = sp.Symbol(safe_name)
            state_to_safe[sname] = safe_name
            local_dict[safe_name] = sym
        state_syms.append(sym)

    sorted_states_desc = sorted(states_list, key=len, reverse=True)
    rhs_cleaned = []
    for sname in states_list:
        rhs_str = equations.get(sname, "0").replace('^', '**')
        for st in sorted_states_desc:
            rhs_str = rhs_str.replace(f"[{st}]", state_to_safe[st])
        for st in sorted_states_desc:
            if state_to_safe[st] != st:
                rhs_str = rhs_str.replace(st, state_to_safe[st])
        rhs_str = rhs_str.replace('[', '').replace(']', '')
        for ident in set(re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\b', rhs_str)):
            if ident not in local_dict:
                local_dict[ident] = sp.Symbol(ident)
        rhs_cleaned.append(rhs_str)

    rhs_exprs = [sp.sympify(r, locals=local_dict) for r in rhs_cleaned]
    system = sp.Matrix(rhs_exprs)
    all_symbols = system.free_symbols
    params_syms = sorted(list(all_symbols - set(state_syms) - {t_sym, G_sym}), key=lambda x: str(x))
    return states_list, state_syms, t_sym, G_sym, rhs_exprs, params_syms


def classify_param_kind(label):
    """Classifies a kinetic parameter name as ``'tau'``, ``'rate'``, or ``'dimless'``."""
    lname = label.lower()
    if lname.startswith('tau') or (lname.startswith('t') and len(lname) > 1 and lname[1].isdigit()):
        return 'tau'
    if lname.startswith('k') or 'rate' in lname or lname in (
        'alpha', 'beta_rad', 'gamma_ann', 'gamma_tta', 'gamma_auger'
    ):
        return 'rate'
    if 'gamma' in lname or 'branch' in lname or 'yield' in lname or 'phi' in lname or lname in ('a', 'f', 'eta'):
        return 'dimless'
    return 'rate'


def compile_ode_model(equations_or_script, initial_states=None, dark_states=None, name="SymPy Hybrid Model"):
    """
    Compiles an ODE script string or ``{state: rhs}`` dictionary into a
    headless :class:`~spark.core.models.KMatrixModel`.

    Parameters
    ----------
    equations_or_script : str or dict
        Either a multi-line ODE script (e.g. ``"dN/dt = -k1*N - gamma*N^2"``) or
        a dictionary mapping state names to RHS expressions.
    initial_states : list of str, optional
        States populated at ``t = 0``. Defaults to ``[states_list[0]]``.
    dark_states : list of str, optional
        States whose concentrations are tracked kinetically but zeroed in the SAS matrix.
    name : str, optional
        Human-readable model name.

    Returns
    -------
    KMatrixModel
        Compiled kinetic model ready for :class:`~spark.core.fitting.global_fitter.GlobalFitter`.
    """
    if isinstance(equations_or_script, str):
        equations, err = parse_ode_lines(equations_or_script)
        if err:
            raise ValueError(err)
    elif isinstance(equations_or_script, dict):
        equations = dict(equations_or_script)
    else:
        raise TypeError("equations_or_script must be a script string or a dict.")

    if not equations:
        raise ValueError("No kinetic equations found.")

    states_list, state_syms, t_sym, G_sym, rhs_exprs, params_syms = sympify_system(equations)

    if initial_states is None or len(initial_states) == 0:
        init_list = [states_list[0]]
    else:
        init_list = [s.strip() for s in initial_states if s and s.strip()]
        invalid = [s for s in init_list if s not in states_list]
        if invalid:
            raise ValueError(f"Initial state(s) do not exist in equations: {invalid}")

    dark_list = [s.strip() for s in (dark_states or []) if s and s.strip() in states_list]

    system = sp.Matrix(rhs_exprs)
    K_matrix_sym = system.jacobian(state_syms)

    is_linear = True
    for element in K_matrix_sym:
        if element.free_symbols.intersection(set(state_syms)):
            is_linear = False
            break
    if system.free_symbols.intersection({t_sym, G_sym}):
        is_linear = False
    if is_linear:
        zero_subs = {s: 0 for s in state_syms}
        if any(sp.simplify(expr.subs(zero_subs)) != 0 for expr in rhs_exprs):
            is_linear = False

    param_labels = [str(p) for p in params_syms]

    model = KMatrixModel(name)
    model.states = states_list
    model.param_labels = param_labels
    model.initial_states = init_list
    model.dark_states = dark_list
    model.is_linear = is_linear
    model.param_kinds = [classify_param_kind(lbl) for lbl in param_labels]

    args_list = [t_sym, G_sym] + list(state_syms) + params_syms
    model.rhs_func = sp.lambdify(args_list, system, 'numpy')
    model.jac_func = sp.lambdify(args_list, K_matrix_sym, 'numpy')
    model.has_G = G_sym in system.free_symbols

    def numerical_get_concentration_matrix(self_obj, x_nl_params, t_axis, w, t0, use_art=False, artifact_mode='both'):
        N = len(self_obj.states)
        t_arr = np.asarray(t_axis, dtype=float)
        w_safe = max(float(w), 1e-18)
        t0_val = float(t0)

        t_pump_start = t0_val - 4.5 * w_safe
        t_pump_end = t0_val + 4.5 * w_safe

        init_indices = [
            self_obj.states.index(root)
            for root in getattr(self_obj, 'initial_states', [])
            if root in self_obj.states
        ] or [0]

        params_tuple = tuple(float(p) for p in x_nl_params)
        g_pref = 2.0 * np.sqrt(np.log(2.0)) / (w_safe * np.sqrt(np.pi))
        g_exp_coeff = -4.0 * np.log(2.0) / (w_safe ** 2)

        def _eval_G(t_val):
            arg = g_exp_coeff * ((t_val - t0_val) ** 2)
            if arg < -700.0:
                return 0.0
            return g_pref * np.exp(arg)

        def vector_field(t_val, y):
            G_val = _eval_G(t_val)
            res = np.asarray(self_obj.rhs_func(t_val, G_val, *y, *params_tuple), dtype=float).ravel()
            if not self_obj.has_G:
                for idx0 in init_indices:
                    res[idx0] += G_val
            return np.nan_to_num(res, nan=0.0, posinf=1e12, neginf=-1e12)

        def jac_field(t_val, y):
            G_val = _eval_G(t_val)
            J = np.asarray(self_obj.jac_func(t_val, G_val, *y, *params_tuple), dtype=float).reshape((N, N))
            return np.nan_to_num(J, nan=0.0, posinf=1e12, neginf=-1e12)

        C = np.zeros((len(t_arr), N), dtype=float)
        mask_during = (t_arr >= t_pump_start) & (t_arr <= t_pump_end)
        mask_after = t_arr > t_pump_end

        y_start = np.zeros(N, dtype=float)
        t_span2 = [t_pump_start, t_pump_end]
        step_safe = max(w_safe / 4.0, 1e-18)

        sol2 = None
        for solver_method in ('BDF', 'Radau', 'RK45'):
            try:
                kw = {'jac': jac_field} if solver_method in ('BDF', 'Radau') else {}
                cand = solve_ivp(
                    vector_field, t_span2, y_start,
                    method=solver_method, rtol=1e-6, atol=1e-8,
                    max_step=step_safe, dense_output=True, **kw
                )
                if cand.success:
                    sol2 = cand
                    break
            except Exception:
                continue

        if sol2 is not None:
            t_eval2 = t_arr[mask_during]
            if len(t_eval2) > 0:
                C[mask_during, :] = sol2.sol(t_eval2).T
            y_end2 = np.asarray(sol2.sol(t_pump_end), dtype=float).ravel()
        else:
            y_end2 = np.zeros(N, dtype=float)

        t_eval3 = t_arr[mask_after]
        if len(t_eval3) > 0:
            order3 = np.argsort(t_eval3)
            t_eval3_sorted = t_eval3[order3]
            t_span3 = [t_pump_end, float(t_eval3_sorted[-1])]
            sol3 = None
            for solver_method in ('BDF', 'Radau', 'RK45'):
                try:
                    kw = {'jac': jac_field} if solver_method in ('BDF', 'Radau') else {}
                    cand = solve_ivp(
                        vector_field, t_span3, y_end2,
                        t_eval=t_eval3_sorted,
                        method=solver_method, rtol=1e-6, atol=1e-8, **kw
                    )
                    if cand.success and cand.y.shape[1] == len(t_eval3_sorted):
                        sol3 = cand
                        break
                except Exception:
                    continue
            if sol3 is not None:
                inv_order = np.argsort(order3)
                C[mask_after, :] = sol3.y.T[inv_order, :]

        C = np.nan_to_num(C, nan=0.0, posinf=1e12, neginf=-1e12)

        if hasattr(self_obj, 'dark_states'):
            for i, state in enumerate(self_obj.states):
                if state in self_obj.dark_states:
                    C[:, i] = 0.0

        if use_art:
            C = np.hstack([C, get_coherent_artifact(t_arr, t0, w, mode=artifact_mode)])
        return C

    if is_linear:
        model.k_func = sp.lambdify(params_syms, K_matrix_sym, 'numpy')

        def linear_get_concentration_matrix(self_obj, x_nl_params, t_axis, w, t0, use_art=False, artifact_mode='both'):
            N = len(self_obj.states)
            t_arr = np.asarray(t_axis, dtype=float)
            t_span = max(float(np.max(t_arr) - np.min(t_arr)), 1e-18) if len(t_arr) > 1 else 1.0

            try:
                K = np.array(self_obj.k_func(*x_nl_params), dtype=float).reshape((N, N))
            except Exception:
                K = np.zeros((N, N), dtype=float)

            diag_vals = np.diagonal(K).copy()
            rel_scale = np.where(np.abs(diag_vals) > 0, np.abs(diag_vals), 1.0 / t_span)
            np.fill_diagonal(K, diag_vals - 1e-9 * rel_scale * np.arange(N))

            eigenvalues, V = np.linalg.eig(K)

            if np.max(np.abs(np.imag(eigenvalues))) > 1e-8 * max(np.max(np.abs(eigenvalues)), 1e-18):
                return numerical_get_concentration_matrix(self_obj, x_nl_params, t_arr, w, t0, use_art, artifact_mode)

            try:
                V_inv = np.linalg.inv(V)
            except np.linalg.LinAlgError:
                V_inv = np.linalg.pinv(V)

            P0 = np.zeros(N)
            if hasattr(self_obj, 'initial_states') and self_obj.initial_states:
                for root in self_obj.initial_states:
                    if root in self_obj.states:
                        P0[self_obj.states.index(root)] = 1.0
            else:
                P0[0] = 1.0

            c = V_inv @ P0
            ev_real = np.real(eigenvalues)
            ev_tol = 1e-12 / t_span
            tau_inf = max(1e8, 1e6 * t_span)
            taus_eff = np.where(ev_real > -ev_tol, tau_inf, -1.0 / np.where(ev_real == 0, -ev_tol, ev_real))

            E_matrix = convolved_exp_vectorized(t_arr, t0, taus_eff, w)

            pops = []
            for i in range(N):
                state_pop = np.zeros_like(t_arr)
                for j in range(N):
                    state_pop += np.real(V[i, j] * c[j]) * E_matrix[:, j]
                if hasattr(self_obj, 'dark_states') and self_obj.states[i] in self_obj.dark_states:
                    state_pop = np.zeros_like(t_arr)
                pops.append(state_pop)

            C = np.column_stack(pops)
            if use_art:
                C = np.hstack([C, get_coherent_artifact(t_arr, t0, w, mode=artifact_mode)])
            return C

        model.get_concentration_matrix = types.MethodType(linear_get_concentration_matrix, model)
    else:
        model.get_concentration_matrix = types.MethodType(numerical_get_concentration_matrix, model)

    def custom_guesses(self_obj):
        ini, low, upp = [], [], []
        tau_defaults = [1.0, 15.0, 200.0, 1500.0, 5000.0]
        tau_idx = 0
        for kind in getattr(self_obj, 'param_kinds', ['rate'] * len(self_obj.param_labels)):
            if kind == 'tau':
                val = tau_defaults[tau_idx] if tau_idx < len(tau_defaults) else 10.0 * (tau_idx + 1)
                ini.append(val); low.append(1e-3); upp.append(1e8)
                tau_idx += 1
            elif kind == 'rate':
                val = 1.0 / tau_defaults[tau_idx] if tau_idx < len(tau_defaults) else 0.05
                ini.append(val); low.append(1e-10); upp.append(1e10)
                tau_idx += 1
            else:
                ini.append(0.5); low.append(0.0); upp.append(1e6)
        return np.array(ini, dtype=float), np.array(low, dtype=float), np.array(upp, dtype=float)

    model.get_default_guesses_and_bounds = types.MethodType(custom_guesses, model)
    return model
