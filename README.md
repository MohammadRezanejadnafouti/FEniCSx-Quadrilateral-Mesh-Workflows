# FEniCSx Quadrilateral Mesh Workflows

An educational comparison of three quadrilateral mesh-generation and import workflows for two independent finite element problems on a tapered two-dimensional domain: steady-state heat conduction and linear elasticity. An additional coordinate mapping implementation is included for the elasticity problem.

**Mohammad Rezanejadnafouti**  
Department of Civil Engineering, Case Western Reserve University  
mxr861@case.edu

## Overview

The same geometry, mesh resolution and boundary conditions are used within each physical problem. The aim is to demonstrate that different mesh-generation routes can reproduce the same discrete finite element solution, not to couple the thermal and mechanical fields.

The three routes are:

1. **Coordinate mapping:** generate a structured rectangle in DOLFINx and transform its vertical coordinates to form a trapezoid.
2. **Direct Gmsh import:** generate a transfinite, recombined quadrilateral mesh with Gmsh, mark boundary entities by physical groups, and import the model directly into DOLFINx.
3. **Gmsh + Meshio:** generate a Gmsh mesh, convert the quadrilateral cells and boundary lines to XDMF with Meshio, and read them into DOLFINx.

The alternative elasticity mapping starts from a square, scales its height, and then maps the resulting rectangle. For the parameters used here, it produces the same coordinates as the simple mapping; it is an alternative implementation, not a different mechanical problem.

## Geometry and discretization

**Notation:** Vectors and tensors of every order (including matrices) are denoted by bold symbols. Scalars and individual scalar components are not bold.

The trapezoid has vertices `(0, 0)`, `(2, 0.5)`, `(2, 1)` and `(0, 1)` in meters. The original rectangle is 2 m wide and 1 m high. The simple mapping is

$$
 x'=x,\qquad y'=y+\frac{x}{4}(1-y),
$$

where the numerical coordinates correspond to the stated geometry in meters. All seven runs use a 4 × 4 mesh: **16 quadrilateral cells and 25 nodes**, with first-order tensor-product Lagrange elements. Gmsh's printed total of 36 elements includes lower-dimensional geometric entities as well as the 16 surface cells.

## 1. Steady-state heat conduction

The scalar temperature field satisfies

$$
-\boldsymbol{\nabla}\cdot(k\boldsymbol{\nabla} T)=s.
$$

The weak form implemented in the scripts is

$$
\int_\Omega k\boldsymbol{\nabla} T\cdot\boldsymbol{\nabla} v\,d\Omega
=\int_\Omega sv\,d\Omega+\int_{\Gamma_{\mathrm{top}}}qv\,d\Gamma.
$$

| Parameter | Value |
|---|---:|
| Conductivity, `k` | 5 |
| Volumetric source, `s` | 6 |
| Signed natural boundary term, `q` | −20 |
| Left and bottom boundaries | T = 0 |
| Right boundary | Zero natural flux |

The prescribed top flux is outward (the weak-form boundary term is negative), so negative nodal temperatures relative to the prescribed zero are consistent with the sign convention. No absolute temperature scale is assumed.

| Workflow | Script | Minimum T | Maximum T |
|---|---|---:|---:|
| Coordinate mapping | [heat_coordinate_mapping.py](heat_coordinate_mapping.py) | −2.2707 | 0.0000 |
| Direct Gmsh import | [heat_gmsh.py](heat_gmsh.py) | −2.2707 | 0.0000 |
| Gmsh + Meshio | [heat_gmsh_meshio.py](heat_gmsh_meshio.py) | −2.2707 | 0.0000 |

All 25 nodal temperatures match by physical location to the four decimal places printed in the runs. The minimum occurs at `(1, 1)`.

| Coordinate mapping | Direct Gmsh import | Gmsh + Meshio |
|---|---|---|
| ![Mapped heat conduction](heat_coordinate_mapping.png) | ![Gmsh heat conduction](heat_gmsh.png) | ![Meshio heat conduction](heat_gmsh_meshio.png) |

The temperature figures use PyVista; visible diagonal rendering lines are not evidence that the actual finite element mesh is triangular. The Meshio run explicitly reported the DOLFINx cell type as quadrilateral.

## 2. Two-dimensional linear elasticity

The displacement field satisfies small-strain mechanical equilibrium:

$$
\boldsymbol{\nabla}\cdot\boldsymbol{\sigma}+\mathbf{b}=\mathbf{0},\qquad
\boldsymbol{\varepsilon}(\mathbf{u})=\frac12\left(\boldsymbol{\nabla}\mathbf{u}+(\boldsymbol{\nabla}\mathbf{u})^T\right).
$$

The scripts use the isotropic plane-stress constitutive law

$$
\boldsymbol{\sigma}=2\mu\boldsymbol{\varepsilon}+\lambda_{\mathrm{ps}}\mathrm{tr}(\boldsymbol{\varepsilon})\mathbf{I},
\qquad \lambda_{\mathrm{ps}}=\frac{E\nu}{1-\nu^2}.
$$

| Parameter | Value |
|---|---:|
| Young's modulus | 30 MPa |
| Poisson's ratio | 0.30 |
| Body force $\mathbf{b}$ | $\mathbf{b}=\mathbf{0}$ |
| Top traction $\mathbf{t}$ | $\mathbf{t}=(0,-20)^T$ Pa |
| Left boundary | $\mathbf{u}=\mathbf{0}$ (both components fixed) |
| Bottom and right boundaries | Traction-free |

| Workflow | Script | Maximum displacement magnitude (m) |
|---|---|---:|
| Coordinate mapping | [elasticity_coordinate_mapping.py](elasticity_coordinate_mapping.py) | 2.594036e−05 |
| Direct Gmsh import | [elasticity_gmsh.py](elasticity_gmsh.py) | 2.594036e−05 |
| Gmsh + Meshio | [elasticity_gmsh_meshio.py](elasticity_gmsh_meshio.py) | 2.594036e−05 |
| Alternative mapping | [elasticity_alternative_mapping.py](elasticity_alternative_mapping.py) | 2.594036e−05 |

The displacement components agree at all 25 corresponding nodes to the displayed precision. Minimum displacement magnitude is zero on the fixed left edge. At `(2, 1)`, the reported components are `u_x = 6.798813e-06 m` and `u_y = -2.503355e-05 m`; the magnitude is approximately 25.94 micrometers. The minimum vertical displacement is approximately −25.03 micrometers.

The figures superimpose the original mesh (black) and the deformed mesh (red). All displacement plots use a **visualization factor of 9221**; the actual displacement values are not amplified in the solve.

| Coordinate mapping | Direct Gmsh import |
|---|---|
| ![Mapped elasticity mesh](elasticity_coordinate_mapping.png) | ![Gmsh elasticity mesh](elasticity_gmsh.png) |

| Gmsh + Meshio | Alternative coordinate mapping |
|---|---|
| ![Meshio elasticity mesh](elasticity_gmsh_meshio.png) | ![Alternative coordinate mapping](elasticity_alternative_mapping.png) |

## Reproduce the examples

Use a Python environment containing FEniCSx/DOLFINx, UFL, MPI and PETSc Python bindings. In addition, NumPy and Matplotlib are used throughout; Gmsh is needed by the Gmsh scripts, Meshio by the two XDMF conversion scripts, and PyVista by the heat-conduction visualizations. The reported runs were performed by the author in a FEniCSx environment under WSL. These examples are intended for single-process execution; the local nodal post-processing has not been validated for distributed MPI runs.

From the repository root, for example:

```bash
python heat_coordinate_mapping.py
python heat_gmsh.py
python heat_gmsh_meshio.py
python elasticity_coordinate_mapping.py
python elasticity_gmsh.py
python elasticity_gmsh_meshio.py
python elasticity_alternative_mapping.py
```

Each script prints nodal results and writes the corresponding PNG figure. The original XDMF output names (`heat_solution.xdmf` or `results.xdmf`, and the associated HDF5 data) are shared across variants. Meshio examples additionally generate `mesh.msh`, `mesh.xdmf` and `facets.xdmf`. To retain all generated XDMF files and keep the committed example figures unchanged, run individual scripts from separate output directories, e.g.:

```bash
mkdir -p runs/heat_gmsh
cd runs/heat_gmsh
python ../../heat_gmsh.py
```

Dependencies can be obtained through a supported FEniCSx installation; numerical libraries such as PETSc should be compatible with that environment. See the official project sites for installation instructions:

- [FEniCS Project](https://fenicsproject.org/)
- [Gmsh](https://gmsh.info/)
- [Meshio](https://github.com/nschloe/meshio)
- [PyVista](https://pyvista.org/)

## Results and scope

[results_summary.csv](results_summary.csv) records the extrema reported by the author for all seven runs. The seven PNGs are the actual supplied run outputs, renamed to match their corresponding scripts. The agreement demonstrates reproducibility across these mesh construction/import paths for this problem setup. It is not a mesh convergence study, an independent analytical verification, or a performance comparison.

Publication preparation: the original solver formulations, boundary conditions and material inputs were retained; the number of elements was standardized to 16, author headers and descriptive file/output names were added, and the direct-Gmsh elasticity plotting connectivity was remapped to the sorted nodal indexing. The plotting correction does not change the solved displacement field. The author reran the corrected plot. The packaged scripts were syntax-checked, but were not independently re-executed in a separate FEniCSx environment.
