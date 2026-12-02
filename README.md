# SUNDIALS: SUite of Nonlinear and DIfferential/ALgebraic equation Solvers

## 1. Overview

[SUNDIALS](https://computing.llnl.gov/projects/sundials) is an open-source family of numerical solver packages developed at Lawrence Livermore National Laboratory (LLNL) and distributed under a BSD-style license. Its purpose is to provide robust, production-quality time integrators and nonlinear solvers that can be embedded in larger simulation codes, and that scale from a laptop to large distributed-memory and GPU-accelerated supercomputers.

[SUNDIALS on GitHub](https://github.com/llnl/sundials)

The suite addresses three closely related mathematical problem classes:

1. **Ordinary differential equations (ODEs)** in explicit or implicit form, typically stiff, of the form y' = f(t, y), y(t0) = y0.
2. **Differential-algebraic equations (DAEs)**, which mix differential and algebraic constraints, of the form F(t, y, y') = 0.
3. **Nonlinear algebraic systems**, of the form F(u) = 0, which arise inside implicit time stepping and in many standalone problems.

Because these problem classes meet in practice (an implicit ODE step is itself a nonlinear algebraic solve, and the solves rely on linear algebra), SUNDIALS is built as a set of interoperating packages that share a common infrastructure of vector, matrix, linear-solver and nonlinear-solver abstractions.

The software is widely used in engineering, earth-system modelling, chemical kinetics, circuit simulation, plasma physics, computational biology and quantitative finance, and it is also a dependency of many higher-level scientific frameworks.

## 2. History and lineage

The SUNDIALS project grew out of earlier LLNL solvers, most notably the ODEPACK family, from which the CVODE integrator descends, and the DASSL/IDA lineage for DAEs. Alan Hindmarsh, Carol Woodward, Radu Serban, Daniel Reynolds, David Gardner, Slaven Peles, Cody Balos and others have been principal contributors. The first public release, version 1.0, appeared in July 2002. The major 2005 paper in ACM Transactions on Mathematical Software documented the suite and remains the canonical reference.

Over the years the design moved from purely serial, fixed-format C code toward a modular architecture with explicit abstract interfaces, GPU support, a command-line and logging infrastructure, and official language bindings. The 6.x series established the modern module structure, and the 7.x series (starting with 7.0.0 in February 2024) has added further solver capabilities, new vector and matrix backends, and eigenvalue estimation. As of the most recent release reported at the time of writing, version 7.8.0 (June 2026), the project added an improved official Python interface and a new nonlinear solver that detects stiffness and switches automatically between a modified Newton iteration and a fixed-point iteration. Version 7.5.0 (September 2025) introduced command-line control of many options, a dominant eigenvalue estimator interface with power-iteration and Arnoldi implementations, and batched linear solvers built on the Ginkgo library. Users should consult the official release notes for the exact current state, since the project releases several times a year.

## 3. The packages

SUNDIALS contains six solver packages. Each one targets a specific problem class and time-integration strategy.

### 3.1 CVODE

CVODE integrates stiff and nonstiff ODE systems y' = f(t, y). It uses variable-order, variable-step multistep methods: Adams-Moulton formulas for nonstiff problems and Backward Differentiation Formulas (BDF) of orders one through five for stiff problems. The user can select the method family or let the code switch automatically based on detected stiffness. Nonlinear systems arising in each implicit step are solved with Newton iteration, using either user-supplied or internally approximated Jacobians, and the linear systems inside Newton can be solved with direct (dense, band, sparse) or iterative Krylov methods.

Key features include root finding (event detection along the trajectory), user-supplied error weights, constraints on solution components (non-negativity, for example), a rich set of tunable tolerances and step-size controls, and optional preconditioning for Krylov solves. CVODE is the workhorse of the suite for reaction kinetics and many ODE-based models.

### 3.2 CVODES

CVODES extends CVODE with sensitivity analysis. Given a model y' = f(t, y, p) with parameters p, it computes the sensitivities of the solution with respect to p, either by forward sensitivity analysis (integrating the sensitivity equations alongside the state) or by adjoint sensitivity analysis (integrating a backward adjoint problem after a forward solve, which is efficient when there are many parameters and few objective functions). Adjoint methods require checkpointing of the forward solution, and CVODES supports this through a selection of checkpointing strategies. Sensitivity information is essential for gradient-based parameter estimation, optimal control, and uncertainty quantification.

### 3.3 ARKODE

ARKODE is the most mathematically general time integration package in the suite. It solves problems of the form M y' = f_E(t, y) + f_I(t, y), where M is an optional mass matrix, f_E is treated explicitly and f_I implicitly. This makes it suitable for additive implicit-explicit (IMEX) splitting, where stiff parts are integrated implicitly and nonstiff parts explicitly.

ARKODE provides a broad library of Runge-Kutta methods: explicit Runge-Kutta (ERK) methods, diagonally implicit Runge-Kutta (DIRK) methods, and additive Runge-Kutta (ARK) IMEX pairs, along with adaptive error control via embedded methods. It also includes multirate infinitesimal (MRI) methods for problems where different components evolve on very different time scales and benefit from taking larger steps for slow dynamics and smaller steps for fast dynamics. ARKODE offers both fixed-step and adaptive-step modes, a choice of stage-based nonlinear solvers, and support for mass matrices, which are important for many finite element discretisations. Historically the functionality is grouped under ARKStep and ERKStep and MRIStep names, which are now unified under the ARKODE umbrella.

### 3.4 IDA

IDA solves differential-algebraic equations in fully implicit form, F(t, y, y') = 0, with initial conditions y(t0) and y'(t0) that must be consistent. It uses variable-order, variable-step BDF methods, in the tradition of the DASSL code. IDA is the standard tool when a model naturally contains algebraic constraints, such as Kirchhoff's laws in circuit models, index-1 constraints in mechanical systems, or algebraic equations of state in process simulation. It includes consistent-initialisation utilities that help compute consistent initial values for y' and algebraic variables, and it supports root finding, constraints, and the same family of linear solvers as CVODE.

### 3.5 IDAS

IDAS is the sensitivity-enabled extension of IDA, providing forward and adjoint sensitivity analysis for DAE systems F(t, y, y', p) = 0. The mathematical structure parallels CVODES, but the sensitivity equations are themselves DAEs, which makes the implementation more demanding.

### 3.6 KINSOL

KINSOL solves nonlinear algebraic systems F(u) = 0. It implements several globalised Newton-type methods: inexact Newton iteration with Krylov linear solvers, Picard iteration, and fixed-point iteration with Anderson acceleration. Line-search, trust-region-style damping, and other globalisation strategies make it robust for difficult nonlinear problems. KINSOL can be used standalone for steady-state problems, and it is also the nonlinear engine behind many implicit integrator solves in larger codes. Preconditioning and user-supplied Jacobian-vector products are central to its use in large-scale problems.

## 4. The shared infrastructure

What distinguishes SUNDIALS from a collection of unrelated codes is the shared layer of abstract interfaces. Each interface is defined as a set of operations that a concrete implementation must provide, and the packages are written against these operations rather than against any particular data layout. The principal abstractions are:

- **NVECTOR**: the vector abstraction. Implementations exist for serial and OpenMP and Pthreads shared-memory contexts, MPI-distributed vectors, and GPU-resident vectors for CUDA, HIP, SYCL, and performance-portability layers such as RAJA and Kokkos. A user can provide their own vector type by implementing the required operations.
- **SUNMATRIX**: matrix abstraction. Dense, band, and sparse matrix types are provided, along with support for matrix-free operation, in which only the action of the Jacobian on a vector is needed.
- **SUNLINSOL**: linear solver abstraction. Direct solvers include dense and band LU factorisations and interfaces to sparse direct solvers such as KLU, SuperLU_MT, and SuperLU_DIST. Iterative solvers include GMRES, flexible GMRES, preconditioned conjugate gradients, BiCGStab, and TFQMR. Interfaces to external libraries such as Ginkgo for batched and GPU-accelerated linear algebra are available.
- **SUNNONLINSOL**: nonlinear solver abstraction, used by the integrators for the algebraic systems that arise in each implicit step. It allows the Newton, fixed-point, and other iterations to be swapped without modifying the integrator.
- **SUNMEMORY**: memory management abstraction, which lets the suite allocate and transfer data across host and device memory spaces.
- **SUNADJOINT** and related utilities: infrastructure for adjoint sensitivity analysis and checkpointing.
- **SUNDOMEIGEST**: dominant eigenvalue estimators, used in stability and step-size logic, with power-iteration and Arnoldi implementations.

Because all packages depend on these interfaces, a user can, for example, integrate a model with CVODE using a GPU vector and a Krylov linear solver, then switch to IDA with a sparse direct solver, by changing a few constructor calls rather than rewriting the model code.

## 5. Parallelism and hardware support

SUNDIALS is designed for high-performance computing. Its parallel support includes:

- **Distributed memory** through MPI, with vector types that partition data across ranks and communication-aware implementations of inner products and norms.
- **Shared memory** through OpenMP and POSIX threads.
- **Accelerators** through CUDA for NVIDIA GPUs, HIP for AMD GPUs, and SYCL for Intel and other devices. Performance-portability frameworks such as Kokkos and RAJA are also supported.
- **Hybrid parallelism** combining MPI with threads or GPUs, which is the typical configuration on modern clusters.

The design allows the time integration logic to remain identical across these back ends, so a model that runs on a workstation can move to a GPU cluster with changes confined to the vector and linear solver choices.

## 6. Usage model and interfaces

A typical SUNDIALS application follows a common pattern. The user creates a solver object, supplies the right-hand side function (and optionally a Jacobian, Jacobian-vector product, preconditioner setup and solve routines, root function, and constraint or tolerance information) as C callbacks, selects linear and nonlinear solver objects, sets tolerances and other options, and then repeatedly calls the integrator to advance the solution to requested output times. Errors and diagnostics are reported through a logging system, and runtime statistics such as step counts, function evaluations, and Newton iterations are queryable after or during a run.

The primary language is C, with a stable, documented API. Fortran 2003 interfaces are provided for each package, enabling use from legacy scientific codes. The project has also developed an official Python interface, which has been improved in recent releases, and third-party bindings exist for Julia (through the Sundials.jl package) and other environments. Build and installation rely on CMake, and the suite can be built as a single bundle so that all packages share consistent versions of the common modules.

The suite includes a substantial set of examples and user guides for each package, covering both the mathematical background and the programming interface. Command-line control of options, introduced in the 7.x line, lets users adjust many settings without recompiling.

## 7. Numerical design considerations

Several design principles recur throughout SUNDIALS and are worth understanding in practice:

- **Adaptive error control.** Integrators choose step sizes and orders to keep local error estimates within user-specified absolute and relative tolerances, with component-wise or vector-norm weighting.
- **Stiffness handling.** Implicit methods (BDF, implicit Runge-Kutta, IMEX splittings) are used when the problem is stiff, avoiding the severe stability limits of explicit methods.
- **Jacobian strategy.** Users can supply exact Jacobians, or allow the package to form finite-difference approximations, or work matrix-free with Jacobian-vector products. The choice affects both accuracy and cost, and the solver reuses Jacobian information across steps to save work.
- **Preconditioning.** For large Krylov-based solves, user-supplied preconditioners are central to performance, and the interface cleanly separates preconditioner setup from application.
- **Consistency and initialisation.** DAE problems require consistent initial conditions, and the suite provides utilities to compute them.
- **Robustness features.** Root finding, solution constraints, and step-size recovery strategies help users handle events, physical bounds, and difficult transients.

## 8. Typical application areas

SUNDIALS appears in a wide range of applications. Representative domains include:

- **Chemical kinetics and combustion**, where stiff systems of reaction rate equations are integrated with BDF methods.
- **Circuit and device simulation**, where modified nodal analysis produces DAEs solved with IDA-type methods.
- **Climate, weather, and earth-system modelling**, where large, partitioned, IMEX or multirate formulations are used, often on GPU-accelerated platforms.
- **Plasma physics and fusion research**, where multi-scale time integration and large sparse Jacobians are common.
- **Mechanical and multibody dynamics**, where DAE formulations describe constrained motion.
- **Process engineering and power systems**, where large algebraic and differential models require robust nonlinear and DAE solvers.
- **Parameter estimation and optimal control**, where CVODES and IDAS sensitivity capabilities supply gradients for optimisation.
- **Computational biology and pharmacokinetics**, where stiff ODE models of metabolic and signalling networks are integrated.

## 9. Strengths and limitations

The principal strengths of SUNDIALS are its maturity, numerical robustness, breadth of methods, modular design, careful attention to parallel and GPU performance, and an open, permissive license. Its shared-interface architecture makes it practical to experiment with linear solvers, vector types and hardware back ends without rewriting models.

Its limitations are also worth stating. The C API is more verbose than high-level interfaces in languages such as Python or MATLAB, so users often rely on wrappers for prototyping. Choosing good preconditioners and linear solvers for large problems still requires numerical expertise. Adjoint sensitivity analysis requires careful management of checkpointing and memory. Finally, as with any library, the best results depend on supplying accurate Jacobians and sensible tolerances, and on understanding the problem's stiffness and index structure.

## 10. Summary

SUNDIALS is a comprehensive, production-grade suite for solving ODEs, DAEs, and nonlinear algebraic systems. It comprises six packages (CVODE, CVODES, ARKODE, IDA, IDAS, and KINSOL) built on a shared set of abstract vector, matrix, linear solver, and nonlinear solver interfaces. Its methods span BDF and Adams multistep formulas, Runge-Kutta families including IMEX and multirate schemes, Newton-Krylov and fixed-point nonlinear solvers, and forward and adjoint sensitivity analysis. It runs across serial, shared-memory, distributed-memory, and GPU platforms, and it is accessible from C, Fortran, Python, and Julia. For anyone building simulation software that involves stiff dynamics, constraints, or large-scale nonlinear solves, SUNDIALS is among the most established and widely deployed options available.
