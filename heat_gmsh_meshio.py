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
import meshio

from dolfinx import fem, default_scalar_type
from dolfinx.fem import Constant, dirichletbc, functionspace
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import XDMFFile
from ufl import TrialFunction, TestFunction, Measure, dx, grad, inner

# Physical tags in gmsh
LEFT_TAG = 1
BOTTOM_TAG = 2
TOP_TAG = 3
DOMAIN_TAG = 4


# Geometry #
#----------#
def create_geometry(Lx, Ly, nx, ny):
    gmsh.initialize()
    try:
        gmsh.model.add("trapezoid")

        # Points
        p1 = gmsh.model.geo.addPoint(0, 0, 0, 0.1)
        p2 = gmsh.model.geo.addPoint(Lx, 0.5, 0, 0.1)
        p3 = gmsh.model.geo.addPoint(Lx, Ly, 0, 0.1)
        p4 = gmsh.model.geo.addPoint(0, Ly, 0, 0.1)

        # Lines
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
        gmsh.model.setPhysicalName(1, LEFT_TAG, "left")

        gmsh.model.addPhysicalGroup(1, [l1], BOTTOM_TAG)
        gmsh.model.setPhysicalName(1, BOTTOM_TAG, "bottom")

        gmsh.model.addPhysicalGroup(1, [l3], TOP_TAG)
        gmsh.model.setPhysicalName(1, TOP_TAG, "top")

        gmsh.model.addPhysicalGroup(2, [surface], DOMAIN_TAG)
        gmsh.model.setPhysicalName(2, DOMAIN_TAG, "domain")

        # Structured mesh
        gmsh.model.mesh.setTransfiniteCurve(l1, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l2, ny + 1)
        gmsh.model.mesh.setTransfiniteCurve(l3, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l4, ny + 1)
        gmsh.model.mesh.setTransfiniteSurface(surface)

        # اگر این خط فعال باشد مش چهارضلعی می‌شود
        gmsh.model.mesh.setRecombine(2, surface)

        

        gmsh.model.mesh.generate(2)

        mesh_file = "mesh.msh"
        gmsh.write(mesh_file)
        

    finally:
        gmsh.finalize()
        
    return mesh_file


# Simulation #
#------------#
Lx = 2.0
Ly = 1.0
Nel = 16
k = 5
heat_source = 6
heat_flux = 20

nx = int(np.sqrt(Nel))
ny = int(np.sqrt(Nel))
if nx * ny != Nel:
    raise ValueError("Nel must be a perfect square for this structured mesh")

# 1) Create mesh
mesh_file = create_geometry(Lx, Ly, nx, ny)

# 2) Read msh and detect cell type automatically
msh = meshio.read(mesh_file)
print("Cell types in msh:", msh.cells_dict.keys())

if "quad" in msh.cells_dict:
    cell_type = "quad"
elif "triangle" in msh.cells_dict:
    cell_type = "triangle"
else:
    raise ValueError("No supported 2D cell type found in mesh.")

print("Selected cell type:", cell_type)

cells_2d = msh.cells_dict[cell_type]
domain_data = msh.cell_data_dict["gmsh:physical"][cell_type]

# Write domain mesh
meshio.write(
    "mesh.xdmf",
    meshio.Mesh(
        points=msh.points,
        cells=[(cell_type, cells_2d)],
        cell_data={"name_to_read": [domain_data]},
    ),
)

# Write facet mesh
facet_cells = msh.cells_dict["line"]
facet_data = msh.cell_data_dict["gmsh:physical"]["line"]

meshio.write(
    "facets.xdmf",
    meshio.Mesh(
        points=msh.points,
        cells=[("line", facet_cells)],
        cell_data={"name_to_read": [facet_data]},
    ),
)

# 3) Read mesh in dolfinx
# Read domain
with XDMFFile(MPI.COMM_WORLD, "mesh.xdmf", "r") as xdmf:
    domain = xdmf.read_mesh(name="Grid")
    cell_tags = xdmf.read_meshtags(domain, name="Grid")

domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)
# Read facets
with XDMFFile(MPI.COMM_WORLD, "facets.xdmf", "r") as xdmf:
    facet_tags = xdmf.read_meshtags(domain, name="Grid")

print("DOLFINx cell type:", domain.topology.cell_name())

# Dimension
tdim = domain.topology.dim
fdim = tdim - 1

# Function space
V = functionspace(domain, ("Lagrange", 1))
u = TrialFunction(V)
w = TestFunction(V)

# Boundary conditions
u_D = default_scalar_type(0)

left_boundary_facets = facet_tags.find(LEFT_TAG)
dofs_left = fem.locate_dofs_topological(V, fdim, left_boundary_facets)
bc_left = dirichletbc(u_D, dofs_left, V)

bottom_boundary_facets = facet_tags.find(BOTTOM_TAG)
dofs_bottom = fem.locate_dofs_topological(V, fdim, bottom_boundary_facets)
bc_bottom = dirichletbc(u_D, dofs_bottom, V)

ds = Measure("ds", domain=domain, subdomain_data=facet_tags)

# Weak form
s = Constant(domain, default_scalar_type(heat_source))
q = Constant(domain, default_scalar_type(-heat_flux))
a = k * inner(grad(w), grad(u)) * dx
L = w * s * dx + w * q * ds(TOP_TAG)

# Solve
problem = LinearProblem(
    a,
    L,
    bcs=[bc_left, bc_bottom],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="Temperature",
)

uh = problem.solve()

# Post-processing
coords = domain.geometry.x
temps = uh.x.array

sort_idx = np.lexsort((-coords[:, 1], coords[:, 0]))

print("\nNode Coordinates and Temperatures:")
for count, idx in enumerate(sort_idx):
    print(
        f"Node {count+1:2d}: (x = {coords[idx,0]:.4f}, y = {coords[idx,1]:.4f}) --> T = {temps[idx]:.4f}"
    )

print(f"\nMax temperature: {temps.max():.4f}")
print(f"Min temperature: {temps.min():.4f}")

# Plot
import pyvista as pv
from dolfinx.plot import vtk_mesh

pv.OFF_SCREEN = True

cells_vtk, cell_types_vtk, points = vtk_mesh(domain, domain.topology.dim)
grid = pv.UnstructuredGrid(cells_vtk, cell_types_vtk, points)
grid.point_data["Temperature"] = uh.x.array

plotter = pv.Plotter()
plotter.add_mesh(
    grid,
    scalars="Temperature",
    cmap="jet",
    show_edges=True,
    edge_color="black",
    scalar_bar_args={"title": "Temperature"},
)
plotter.view_xy()
plotter.show(screenshot="heat_gmsh_meshio.png")

# Save results for ParaView
with XDMFFile(domain.comm, "heat_solution.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)
