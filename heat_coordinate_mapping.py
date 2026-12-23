# Author: Mohammad Rezanejadnafouti (mxr861@case.edu)
# Dept. of Civil Engineering
# Case Western Reserve University

# Imports #
#---------#
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh, default_scalar_type
from dolfinx.fem import Constant, dirichletbc,functionspace
from dolfinx.fem.petsc import LinearProblem
from ufl import grad, sym, TrialFunction, TestFunction, Measure, inner, dot, dx, tr, Identity
from dolfinx.io import XDMFFile

# Geometry #
#----------#
def create_geometry(Lx, Ly, nx, ny):
    """
    Create a structured quadrilateral mesh on [0, Lx] x [0, Ly],
    then map it to a trapezoid with vertices
    (0,0), (2,0.5), (2,1), (0,1).

    Lx: length in x-direction (2.0)
    Ly: height in y-direction (1.0)
    nx: number of elements in x
    ny: number of elements in y
    """
    domain = mesh.create_rectangle(
        MPI.COMM_WORLD,
        ((0.0, 0.0), (Lx, Ly)),
        (nx, ny),
        cell_type=mesh.CellType.quadrilateral,
    )

    x = domain.geometry.x
    # Map y from horizontal lines to slanted bottom edge.
    # bottom: y=0 -> y_new=0.25*x
    # top: y=Ly -> y_new=Ly
    y_old = x[:, 1]
    x_coord = x[:, 0]
    x[:, 1] = 0.25 * x_coord * (1.0 - y_old / Ly) + y_old

    return domain

# Simulation #
#------------#
#:: Problem parameters
Lx = 2.0
Ly = 1.0
Nel = 16
k = 5
heat_source = 6 
heat_flux = 20

#:: Mesh
nx = int(np.sqrt(Nel))
ny = int(np.sqrt(Nel))
if nx * ny != Nel:
    raise ValueError("Nel must be a perfect square for this structured quadrilateral mesh")
domain = create_geometry(Lx, Ly, nx, ny)

#:: Dimension
gdim = domain.geometry.dim  # Geometric dimension (2D)
tdim = domain.topology.dim  # Topological dimension (2 for a surface mesh)
fdim = tdim - 1             # Facet dimension (1D edges in 2D)

#:: Function space
V = functionspace(domain , ('Lagrange', 1))
u = TrialFunction(V)
w = TestFunction(V)

#:: Boundary conditions
def left(x):
    return np.isclose(x[0], 0.0)
def bottom(x):
    return np.isclose(x[1], 0.25 * x[0])

left_boundary_facets = mesh.locate_entities_boundary(domain, fdim, left)
bottom_boundary_facets = mesh.locate_entities_boundary(domain, fdim, bottom)

u_D = default_scalar_type(0)

dofs_left = fem.locate_dofs_topological(V, fdim, left_boundary_facets)
bc_left = dirichletbc(u_D, dofs_left, V)

dofs_bottom = fem.locate_dofs_topological(V, fdim, bottom_boundary_facets)
bc_bottom = dirichletbc(u_D, dofs_bottom, V)

def top(x):
    return np.isclose(x[1], Ly)

top_boundary_facets = mesh.locate_entities_boundary(domain, fdim, top)

marked_facets = np.hstack([top_boundary_facets]).astype(np.int32)
marked_value = np.full_like(top_boundary_facets, 1, dtype= np.int32)
sorted_facets = np.argsort(marked_facets)
facet_tags = mesh.meshtags(
    domain,
    fdim,
    marked_facets[sorted_facets],
    marked_value[sorted_facets],
)
ds = Measure('ds', domain=domain, subdomain_data=facet_tags)

#:: Weak form
s = Constant(domain, default_scalar_type(heat_source))
q = Constant(domain, default_scalar_type(- heat_flux))
a = k* inner(grad(w), grad(u)) * dx
L = w * s * dx + w * q * ds(1)

#:: Solve linear system
problem = LinearProblem(
    a,
    L,
    bcs=[bc_left,bc_bottom],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="Temperature",
)
    
uh = problem.solve()

#:: Post-processing (nodal Temperature)
# -------------------- Nodal Results Output -------------------- #
coords = domain.geometry.x
temps = uh.x.array

sort_idx = np.lexsort((-coords[:,1], coords[:,0]))

print('\nNode Coordinates and Temperatures:')
for count, idx in enumerate(sort_idx):
    print(f'Node {count+1:2d}: (x = {coords[idx,0]:.4f}, y = {coords[idx,1]:.4f}) --> T = {temps[idx]:.4f}')

print(f"\nMax temperature: {temps.max():.4f}")
print(f"Min temperature: {temps.min():.4f}")


# ---------- Plot ----------#
# -------------------- Plot Temperature Field (MATLAB-style) -------------------- #
import pyvista as pv
pv.OFF_SCREEN = True
from dolfinx.plot import vtk_mesh

# Create VTK mesh for plotting
cells, cell_types, points = vtk_mesh(domain, domain.topology.dim)

# Create PyVista mesh
grid = pv.UnstructuredGrid(cells, cell_types, points)

# Add temperature field
grid.point_data["Temperature"] = uh.x.array

# Plot
plotter = pv.Plotter()
plotter.add_mesh(
    grid,
    scalars="Temperature",
    cmap="jet",          # MATLAB colormap
    show_edges=True,
    edge_color="black",
    scalar_bar_args={"title": "Temperature"}
)
plotter.view_xy()
plotter.show(screenshot="heat_coordinate_mapping.png")
# ------------------------------------------------------------------------------- #

# -------------------- Save results for ParaView -------------------- #
with XDMFFile(domain.comm, "heat_solution.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)
# ------------------------------------------------------------------- #
