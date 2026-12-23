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
import gmsh
import meshio

from dolfinx import fem, default_scalar_type
from dolfinx.fem import dirichletbc, functionspace
from dolfinx.fem.petsc import LinearProblem
from dolfinx.io import XDMFFile
from ufl import TrialFunction, TestFunction, Measure, Identity, dx, grad, inner, sym, tr


# Physical tags in gmsh
LEFT_TAG = 1
TOP_TAG = 2
DOMAIN_TAG = 3


def create_geometry(Lx, Ly, nx, ny):
    """
    Create trapezoidal mesh in gmsh and write it to mesh.msh.
    """
    gmsh.initialize()
    try:
        gmsh.model.add("trapezoid")

        p1 = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, 0.1)
        p2 = gmsh.model.geo.addPoint(Lx, 0.5, 0.0, 0.1)
        p3 = gmsh.model.geo.addPoint(Lx, Ly, 0.0, 0.1)
        p4 = gmsh.model.geo.addPoint(0.0, Ly, 0.0, 0.1)

        l1 = gmsh.model.geo.addLine(p1, p2)
        l2 = gmsh.model.geo.addLine(p2, p3)
        l3 = gmsh.model.geo.addLine(p3, p4)
        l4 = gmsh.model.geo.addLine(p4, p1)

        loop = gmsh.model.geo.addCurveLoop([l1, l2, l3, l4])
        surface = gmsh.model.geo.addPlaneSurface([loop])

        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, [l4], LEFT_TAG)
        gmsh.model.setPhysicalName(1, LEFT_TAG, "left")

        gmsh.model.addPhysicalGroup(1, [l3], TOP_TAG)
        gmsh.model.setPhysicalName(1, TOP_TAG, "top")

        gmsh.model.addPhysicalGroup(2, [surface], DOMAIN_TAG)
        gmsh.model.setPhysicalName(2, DOMAIN_TAG, "domain")

        gmsh.model.mesh.setTransfiniteCurve(l1, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l2, ny + 1)
        gmsh.model.mesh.setTransfiniteCurve(l3, nx + 1)
        gmsh.model.mesh.setTransfiniteCurve(l4, ny + 1)
        gmsh.model.mesh.setTransfiniteSurface(surface)
        gmsh.model.mesh.setRecombine(2, surface)

        gmsh.model.mesh.generate(2)

        mesh_file = "mesh.msh"
        gmsh.write(mesh_file)

    finally:
        gmsh.finalize()

    return mesh_file


def build_dolfinx_mesh_from_msh(mesh_file):
    """
    Read .msh with meshio, write domain/facets to XDMF, then read in dolfinx.
    """
    msh = meshio.read(mesh_file)

    if MPI.COMM_WORLD.rank == 0:
        print("Cell types in msh:", list(msh.cells_dict.keys()))

    if "quad" in msh.cells_dict:
        cell_type = "quad"
    elif "triangle" in msh.cells_dict:
        cell_type = "triangle"
    else:
        raise ValueError("No supported 2D cell type found in mesh.")

    if MPI.COMM_WORLD.rank == 0:
        print("Selected meshio cell type:", cell_type)

    cells_2d = msh.cells_dict[cell_type]
    domain_data = msh.cell_data_dict["gmsh:physical"][cell_type]

    # Write domain mesh
    meshio.write(
        "mesh.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],  # Take only x,y coordinates for 2D mesh
            cells=[(cell_type, cells_2d)],
            cell_data={"name_to_read": [domain_data]},
        ),
    )

    if "line" not in msh.cells_dict:
        raise ValueError("No line cells found for facet tags in mesh.")

    facet_cells = msh.cells_dict["line"]
    facet_data = msh.cell_data_dict["gmsh:physical"]["line"]

    # Write facet mesh
    meshio.write(
        "facets.xdmf",
        meshio.Mesh(
            points=msh.points[:, :2],  # Take only x,y coordinates for 2D mesh
            cells=[("line", facet_cells)],
            cell_data={"name_to_read": [facet_data]},
        ),
    )

    # Read domain
    with XDMFFile(MPI.COMM_WORLD, "mesh.xdmf", "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")
        cell_tags = xdmf.read_meshtags(domain, name="Grid")

    domain.topology.create_connectivity(domain.topology.dim - 1, domain.topology.dim)

    # Read facets
    with XDMFFile(MPI.COMM_WORLD, "facets.xdmf", "r") as xdmf:
        facet_tags = xdmf.read_meshtags(domain, name="Grid")

    if MPI.COMM_WORLD.rank == 0:
        print("DOLFINx cell type:", domain.topology.cell_name())

    return domain, cell_tags, facet_tags


def epsilon(u):
    return sym(grad(u))


def sigma(u, lmbda, mu, gdim):
    return lmbda * tr(epsilon(u)) * Identity(gdim) + 2.0 * mu * epsilon(u)


# Simulation #
Lx = 2.0
Ly = 1.0
Nel = 16
E = 3e7
nu = 0.3
body_force = np.array([0.0, 0.0], dtype=np.float64)
traction_top = np.array([0.0, -20.0], dtype=np.float64)
scale = 9221

mu = E / (2.0 * (1.0 + nu))
lame_3d = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
lmbda = 2.0 * mu * lame_3d / (lame_3d + 2.0 * mu)

nx = int(np.sqrt(Nel))
ny = int(np.sqrt(Nel))
if nx * ny != Nel:
    raise ValueError("Nel must be a perfect square for this structured quadrilateral mesh")

mesh_file = create_geometry(Lx, Ly, nx, ny)
domain, cell_tags, facet_tags = build_dolfinx_mesh_from_msh(mesh_file)

gdim = domain.geometry.dim
tdim = domain.topology.dim
fdim = tdim - 1

V = functionspace(domain, ("Lagrange", 1, (gdim,)))
u = TrialFunction(V)
w = TestFunction(V)

left_boundary_facets = facet_tags.find(LEFT_TAG)
dofs_left = fem.locate_dofs_topological(V, fdim, left_boundary_facets)

u_bc = fem.Function(V)
u_bc.x.array[:] = 0.0
bc = dirichletbc(u_bc, dofs_left)

ds = Measure("ds", domain=domain, subdomain_data=facet_tags)

# Robust vector-valued loads for this dolfinx version
b = fem.Function(V)
b.interpolate(lambda x: np.array([body_force[0] * np.ones(x.shape[1]), body_force[1] * np.ones(x.shape[1])]))

t = fem.Function(V)
t.interpolate(lambda x: np.array([traction_top[0] * np.ones(x.shape[1]), traction_top[1] * np.ones(x.shape[1])]))

a = inner(epsilon(w), sigma(u, lmbda, mu, gdim)) * dx
L = inner(w, b) * dx + inner(w, t) * ds(TOP_TAG)

problem = LinearProblem(
    a,
    L,
    bcs=[bc],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="u_",
)

uh = problem.solve()
uh.name = "displacement"

u_vec = uh.x.array
coords_original = domain.geometry.x[:, :gdim].copy()

num_nodes = coords_original.shape[0]
u_nodes = np.zeros((num_nodes, gdim))
for i in range(num_nodes):
    u_nodes[i, 0] = u_vec[2 * i]
    u_nodes[i, 1] = u_vec[2 * i + 1]

order = np.lexsort((coords_original[:, 1], coords_original[:, 0]))
coords_report = coords_original[order]
u_report = u_nodes[order]

if MPI.COMM_WORLD.rank == 0:
    print("\n" + "=" * 80)
    print("NODAL DISPLACEMENTS")
    print("=" * 80)
    print(f"{'Node':<6} {'x [m]':<15} {'y [m]':<15} {'u_x [m]':<15} {'u_y [m]':<15} {'Deformation [m]':<18}")
    print("-" * 80)

    deformation = np.linalg.norm(u_report, axis=1)
    for i in range(num_nodes):
        x, y = coords_report[i, 0], coords_report[i, 1]
        ux, uy = u_report[i, 0], u_report[i, 1]
        def_mag = deformation[i]
        print(f"{i:<6} {x:<15.4f} {y:<15.4f} {ux:<15.6e} {uy:<15.6e} {def_mag:<18.6e}")

    print("\n" + "=" * 80)
    print("Creating comparison plot of original mesh and deformed mesh...")
    print("=" * 80 + "\n")
        # ---------- Max / Min deformation ----------
    max_def = np.max(deformation)
    min_def = np.min(deformation)

    max_node = np.argmax(deformation)
    min_node = np.argmin(deformation)

    print("\n" + "=" * 80)
    print("DEFORMATION SUMMARY")
    print("=" * 80)

    print(f"Maximum deformation : {max_def:.6e} m  (Node {max_node})")
    print(f"Minimum deformation : {min_def:.6e} m  (Node {min_node})")

    print("=" * 80 + "\n")
    domain.topology.create_connectivity(tdim, 0)
    dofmap = domain.geometry.dofmap
    num_cells = domain.topology.index_map(tdim).size_local

    fig, ax = plt.subplots(figsize=(8, 6))
    deformed = coords_original + scale * u_nodes

    def order_pts(p):
        c = p.mean(axis=0)
        ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
        return p[np.argsort(ang)]

    for c in range(num_cells):
        pts = order_pts(coords_original[dofmap[c]])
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
    plt.savefig("elasticity_gmsh_meshio.png", dpi=150)
    plt.close()

with XDMFFile(MPI.COMM_WORLD, "results.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)
