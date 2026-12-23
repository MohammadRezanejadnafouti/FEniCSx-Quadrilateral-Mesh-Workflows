# Author: Mohammad Rezanejadnafouti (mxr861@case.edu)
# Dept. of Civil Engineering
# Case Western Reserve University

# Imports #
#---------#
import os
os.environ["GMSH_SKIP_FINALIZE"] = "1"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpi4py import MPI
from petsc4py import PETSc
import gmsh

from dolfinx import fem, default_scalar_type
from dolfinx.fem import Constant, dirichletbc, functionspace
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import XDMFFile
from dolfinx.io.gmsh import model_to_mesh
from ufl import TrialFunction, TestFunction, Measure, Identity, dx, grad, inner, sym, tr

# Physical tags in gmsh
LEFT_TAG = 1
BOTTOM_TAG = 2
TOP_TAG = 3
DOMAIN_TAG = 4

# Geometry #
#----------#
def create_geometry(Lx, Ly, nx, ny):
    """
    Create a structured quadrilateral mesh on [0, Lx] x [0, Ly],
    then map it to a trapezoid with vertices
    (0,0), (2,0.5), (2,1), (0,1).
    """
    gmsh.initialize()
    try:
        gmsh.model.add('trapezoid')
        # Points
        p1 = gmsh.model.geo.addPoint(0, 0, 0, 0.1)
        p2 = gmsh.model.geo.addPoint(Lx, 0.5, 0, 0.1)
        p3 = gmsh.model.geo.addPoint(Lx, Ly, 0, 0.1)
        p4 = gmsh.model.geo.addPoint(0, Ly, 0, 0.1)
        
        #Lines
        l1 = gmsh.model.geo.addLine(p1, p2)
        l2 = gmsh.model.geo.addLine(p2, p3)
        l3 = gmsh.model.geo.addLine(p3, p4)
        l4 = gmsh.model.geo.addLine(p4, p1)
        
        # Surface
        loop = gmsh.model.geo.addCurveLoop([l1, l2, l3, l4])
        surface = gmsh.model.geo.addPlaneSurface([loop])
        
        gmsh.model.geo.synchronize()
        
        # Physical groups
        gmsh.model.addPhysicalGroup(1, [l4], LEFT_TAG)
        gmsh.model.setPhysicalName(1, LEFT_TAG, 'left')
        
        gmsh.model.addPhysicalGroup(1, [l1], BOTTOM_TAG)
        gmsh.model.setPhysicalName(1, BOTTOM_TAG, 'bottom')
        
        gmsh.model.addPhysicalGroup(1, [l3], TOP_TAG)
        gmsh.model.setPhysicalName(1, TOP_TAG, 'top')
        
        gmsh.model.addPhysicalGroup(2, [surface], DOMAIN_TAG)
        gmsh.model.setPhysicalName(2, DOMAIN_TAG, 'domain')
        
        # Structured quad mesh
        gmsh.model.mesh.setTransfiniteCurve(l1, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l2, ny + 1)
        gmsh.model.mesh.setTransfiniteCurve(l3, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l4, ny + 1)
        gmsh.model.mesh.setTransfiniteSurface(surface)
        gmsh.model.mesh.setRecombine(2, surface)
        
        gmsh.model.mesh.generate(2)
        
        mesh_data = model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)
        domain = mesh_data.mesh
        cell_tags = mesh_data.cell_tags
        facet_tags = mesh_data.facet_tags
        
        
    finally:
        gmsh.finalize()
    
    return domain, cell_tags, facet_tags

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
domain, cell_tags, facet_tags = create_geometry(Lx, Ly, nx, ny)

#:: Dimension
gdim = domain.geometry.dim  # Geometric dimension (2D)
tdim = domain.topology.dim  # Topological dimension (2 for a surface mesh)
fdim = tdim - 1             # Facet dimension (1D edges in 2D)

#:: Function space
V = functionspace(domain , ('Lagrange', 1))
u = TrialFunction(V)
w = TestFunction(V)

#:: Boundary conditions
u_D = default_scalar_type(0)

left_boundary_facets = facet_tags.find(LEFT_TAG)
dofs_left = fem.locate_dofs_topological(V, fdim, left_boundary_facets)
bc_left = dirichletbc(u_D, dofs_left, V)

bottom_boundary_facets = facet_tags.find(BOTTOM_TAG)
dofs_bottom = fem.locate_dofs_topological(V, fdim, bottom_boundary_facets)
bc_bottom = dirichletbc(u_D, dofs_bottom, V)

ds = Measure('ds', domain=domain, subdomain_data=facet_tags)

#:: Weak form
s = Constant(domain, default_scalar_type(heat_source))
q = Constant(domain, default_scalar_type(- heat_flux))
a = k* inner(grad(w), grad(u)) * dx
L = w * s * dx + w * q * ds(TOP_TAG)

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
plotter.show(screenshot="heat_gmsh.png")
# ------------------------------------------------------------------------------- #

# -------------------- Save results for ParaView -------------------- #
with XDMFFile(domain.comm, "heat_solution.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)
# ------------------------------------------------------------------- #
