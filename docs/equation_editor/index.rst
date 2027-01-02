Custom Kinetic Models & Equation Editor
========================================

The **Visual Model Builder & Equation Editor** (implemented in ``spark/gui/model_builder.py``) empowers researchers to define custom reaction mechanisms that go beyond parallel (DAS) and sequential (SAS) schemes.

.. toctree::
   :maxdepth: 2

   visual_builder
   ode_syntax
   irf_convolution
   presets

Overview & Dual-Mode Architecture
---------------------------------

SPARK provides two synchronized interfaces for model design:

1. **Visual Drag-and-Drop Canvas (Grotrian Mode)**:
   - Construct kinetic states as graphical nodes.
   - Draw transition arrows connecting states with associated rate constants ($k$) or lifetimes ($\tau$).
   - Topology changes instantly generate corresponding differential equations in real time.

2. **Symbolic ODE Script Editor (Equation Mode)**:
   - Write reaction rate equations directly in clean, Pythonic syntax (e.g. ``dA/dt = -k1*A + k2*B``).
   - Render live mathematical LaTeX previews powered by SymPy.
   - Choose from pre-configured reaction templates (annihilation, bimolecular recombination, reversible equilibria).

Hybrid Compilation Pipeline
---------------------------

When you click **Compile and Apply**, SPARK executes an intelligent **hybrid compiler**:

.. code-block:: text

   ┌────────────────────────────────────────────────────────┐
   │             User Input: Graph or ODE Script            │
   └───────────────────────────┬────────────────────────────┘
                               │
                               ▼
   ┌────────────────────────────────────────────────────────┐
   │               SymPy Symbolic Expression Parser         │
   └───────────────────────────┬────────────────────────────┘
                               │
               Is the system strictly linear?
               (No state-state products like A*B)
                               │
             ┌─────────────────┴─────────────────┐
             │ YES                               │ NO
             ▼                                   ▼
   ┌───────────────────────────┐       ┌───────────────────────────┐
   │   K-Matrix Eigenvalue     │       │   Backward Differentiation│
   │      Decomposition        │       │      Formula (BDF)        │
   │  (Analytical / Ultra-Fast)│       │   (Numerical Integration) │
   └─────────────┬─────────────┘       └─────────────┬─────────────┘
                 │                                   │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
   ┌────────────────────────────────────────────────────────┐
   │         Convolution with Gaussian IRF: G(t)            │
   └───────────────────────────┬────────────────────────────┘
                               │
                               ▼
   ┌────────────────────────────────────────────────────────┐
   │         VarPro Optimization & SAS Extraction           │
   └────────────────────────────────────────────────────────┘

* **Linear Systems**: Evaluated analytically via matrix diagonalization ($K = V \Lambda V^{-1}$) with scale-invariant degeneracy protection. If a cyclic reaction network produces complex conjugate eigenvalues (e.g., ``A → B → C → A``), SPARK automatically falls back to the exact numerical ODE integrator.
* **Non-Linear Systems**: Evaluated using stiff numerical integration with the **exact analytical SymPy Jacobian** (automatic solver fallback: ``BDF → Radau → RK45``) and overflow guards across any time unit (``fs`` through ``s``).
* **Guided Workflow & Live Preview**: Includes a 3-step Quick Start banner, a color-coded status badge in ``GlobalFitPanel``, and a **Preview Kinetics Curves** button that simulates each state's population $c_i(t)$ (showing dark states as dashed gray) before running a fit.
