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
TOP_TAG = 2
DOMAIN_TAG = 3


# Geometry #
#----------#
def create_geometry(Lx, Ly, nx, ny):
    """
    Create a trapezoidal mesh using GMSH with vertices:
    (0,0), (Lx,0.5), (Lx,Ly), (0,Ly)
    """
    gmsh.initialize()
    try:
        gmsh.model.add("trapezoid")

        # Points
        p1 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, 0.1)
        p2 = gmsh.model.geo.addPoint(Lx, 0.5, 0.0, 0.1)
        p3 = gmsh.model.geo.addPoint(Lx, Ly, 0.0, 0.1)
        p4 = gmsh.model.geo.addPoint(0.0, Ly, 0.0, 0.1)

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

        gmsh.model.addPhysicalGroup(1, [l3], TOP_TAG)
        gmsh.model.setPhysicalName(1, TOP_TAG, "top")

        gmsh.model.addPhysicalGroup(2, [surface], DOMAIN_TAG)
        gmsh.model.setPhysicalName(2, DOMAIN_TAG, "domain")

        # Structured quad mesh
        gmsh.model.mesh.setTransfiniteCurve(l1, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l2, ny + 1)
        gmsh.model.mesh.setTransfiniteCurve(l3, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l4, ny + 1)
        gmsh.model.mesh.setTransfiniteSurface(surface)
        gmsh.model.mesh.setRecombine(2, surface)

        gmsh.model.mesh.generate(2)

        # Compatible with different dolfinx versions
        mesh_data = model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2)

        if hasattr(mesh_data, "mesh"):
            domain = mesh_data.mesh
            cell_tags = mesh_data.cell_tags
            facet_tags = mesh_data.facet_tags
        else:
            domain = mesh_data[0]
            cell_tags = mesh_data[1]
            facet_tags = mesh_data[2]

    finally:
        gmsh.finalize()

    return domain, cell_tags, facet_tags


# Simulation #
#------------#
Lx = 2.0
Ly = 1.0
Nel = 16
E = 3e7
nu = 0.3
body_force = np.array([0.0, 0.0], dtype=np.float64)
traction_top = np.array([0.0, -20.0], dtype=np.float64)
scale = 9221

# Material parameters
mu = E / (2.0 * (1.0 + nu))
lame_3d = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
lmbda = 2.0 * mu * lame_3d / (lame_3d + 2.0 * mu)

# Mesh
nx = int(np.sqrt(Nel))
ny = int(np.sqrt(Nel))
if nx * ny != Nel:
    raise ValueError("Nel must be a perfect square for this structured quadrilateral mesh")

domain, cell_tags, facet_tags = create_geometry(Lx, Ly, nx, ny)

# Dimensions
gdim = domain.geometry.dim
tdim = domain.topology.dim
fdim = tdim - 1

# Function space
V = functionspace(domain, ("Lagrange", 1, (gdim,)))
u = TrialFunction(V)
w = TestFunction(V)

# Boundary condition from gmsh tag
u_D = np.array((0.0, 0.0), dtype=default_scalar_type)
left_boundary_facets = facet_tags.find(LEFT_TAG)
dofs_left = fem.locate_dofs_topological(V, fdim, left_boundary_facets)
bc = dirichletbc(u_D, dofs_left, V)

# Boundary measure
ds = Measure("ds", domain=domain, subdomain_data=facet_tags)


# Mechanics #
#-----------#
def epsilon(u):
    return sym(grad(u))


def sigma(u):
    return lmbda * tr(epsilon(u)) * Identity(gdim) + 2.0 * mu * epsilon(u)


# Weak form
b = Constant(domain, default_scalar_type(body_force))
t = Constant(domain, default_scalar_type(traction_top))
a = inner(epsilon(w), sigma(u)) * dx
L = inner(w, b) * dx + inner(w, t) * ds(TOP_TAG)

# Solve
problem = LinearProblem(
    a,
    L,
    bcs=[bc],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="u_",
)

uh = problem.solve()

# Post-processing
u_vec = uh.x.array
coords = domain.geometry.x[:, :gdim].copy()

num_nodes = coords.shape[0]
u_nodes = np.zeros((num_nodes, gdim))

for i in range(num_nodes):
    u_nodes[i, 0] = u_vec[2 * i]
    u_nodes[i, 1] = u_vec[2 * i + 1]

# Sort nodes for reporting: first by x, then by y
order = np.lexsort((coords[:, 1], coords[:, 0]))
coords = coords[order]
u_nodes = u_nodes[order]


# Output + Visualization
if MPI.COMM_WORLD.rank == 0:
    print("\n" + "=" * 80)
    print("NODAL DISPLACEMENTS")
    print("=" * 80)
    print(f"{'Node':<6} {'x [m]':<15} {'y [m]':<15} {'u_x [m]':<15} {'u_y [m]':<15} {'Deformation [m]':<18}")
    print("-" * 80)

    deformation = np.linalg.norm(u_nodes, axis=1)

    for i in range(num_nodes):
        x, y = coords[i, 0], coords[i, 1]
        ux, uy = u_nodes[i, 0], u_nodes[i, 1]
        def_mag = deformation[i]
        print(f"{i:<6} {x:<15.4f} {y:<15.4f} {ux:<15.6e} {uy:<15.6e} {def_mag:<18.6e}")

    print("\n" + "=" * 80)
    print("Creating comparison plot of original mesh and deformed mesh...")
    print("=" * 80 + "\n")

    domain.topology.create_connectivity(tdim, 0)
    dofmap = np.argsort(order)[domain.geometry.dofmap]  # remap connectivity to sorted nodes
    num_cells = domain.topology.index_map(tdim).size_local

    fig, ax = plt.subplots(figsize=(8, 6))
    deformed = coords + scale * u_nodes

    def order_pts(p):
        c = p.mean(axis=0)
        ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
        return p[np.argsort(ang)]

    for c in range(num_cells):
        pts = order_pts(coords[dofmap[c]])
        pts = np.vstack([pts, pts[0]])
        ax.plot(pts[:, 0], pts[:, 1], "k-", linewidth=2)

    for c in range(num_cells):
        pts = order_pts(deformed[dofmap[c]])
        pts = np.vstack([pts, pts[0]])
        ax.plot(pts[:, 0], pts[:, 1], "r-", linewidth=2)

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]", fontsize=12)
    ax.set_ylabel("y [m]", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig("elasticity_gmsh.png", dpi=150)
    plt.close()

# Save to XDMF
with XDMFFile(MPI.COMM_WORLD, "results.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    uh.name = "displacement"
    xdmf.write_function(uh)
