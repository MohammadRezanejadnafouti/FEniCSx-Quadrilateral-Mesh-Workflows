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
E = 3e7
nu = 0.3
body_force = np.array([0 , 0], dtype=np.float64)
traction_top = np.array([0 , -20], dtype=np.float64)
scale = 9221  # visualization scaling factor

#:: Material parameters
mu = E / (2 * (1 + nu))
lame_3d = E * nu / ((1 + nu) * (1 - 2 * nu))
lmbda = 2 * mu * lame_3d / (lame_3d + 2 * mu)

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
V = functionspace(domain , ('Lagrange', 1, (gdim,)))
u = TrialFunction(V)
w = TestFunction(V)

#:: Boundary conditions
def left(x):
    return np.isclose(x[0], 0.0)

def top(x):
    return np.isclose(x[1], Ly)

left_boundary_facets = mesh.locate_entities_boundary(domain, fdim, left)
top_boundary_facets = mesh.locate_entities_boundary(domain, fdim, top)

u_D = np.array((0,0), default_scalar_type)
dofs_left = fem.locate_dofs_topological(V, fdim, left_boundary_facets)
bc = dirichletbc(u_D, dofs_left, V)

marked_facets = np.hstack([top_boundary_facets]).astype(np.int32)
marked_value = np.full_like(top_boundary_facets , 1, dtype= np.int32)
sorted_facets= np.argsort(marked_facets)
facet_tags = mesh.meshtags(
    domain,
    fdim,
    marked_facets[sorted_facets],
    marked_value[sorted_facets],  
)
ds = Measure('ds', domain=domain , subdomain_data=facet_tags)
#:: Mechanics
def epsilon(u):
    return sym(grad(u))

def sigma(u):
    return lmbda * tr(epsilon(u)) * Identity(gdim) + 2.0 * mu * epsilon(u) 

#:: Weak form
b = Constant(domain, default_scalar_type(body_force))
t = Constant(domain, default_scalar_type(traction_top))
a = inner(epsilon(w), sigma(u)) * dx
L = inner(w, b) * dx + inner(w, t) * ds(1)

#:: Solve linear system
problem = LinearProblem(
    a,
    L,
    bcs=[bc],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="u_",
)
    
uh = problem.solve()

#:: Post-processing (nodal displacements)
u_vec = uh.x.array

coords = domain.geometry.x[:, :gdim].copy()

num_nodes = coords.shape[0]
u_nodes = np.zeros((num_nodes, gdim))

for i in range(num_nodes):
    u_nodes[i, 0] = u_vec[2*i]
    u_nodes[i, 1] = u_vec[2*i + 1]


#:: Output + Visualization

if MPI.COMM_WORLD.rank == 0:

    # ---------- Print nodal displacements ----------
    print("\n" + "="*80)
    print("NODAL DISPLACEMENTS")
    print("="*80)
    print(f"{'Node':<6} {'x [m]':<15} {'y [m]':<15} {'u_x [m]':<15} {'u_y [m]':<15} {'Deformation [m]':<18}")
    print("-"*80)

    deformation = np.linalg.norm(u_nodes, axis=1)

    for i in range(num_nodes):
        x, y = coords[i, 0], coords[i, 1]
        ux, uy = u_nodes[i, 0], u_nodes[i, 1]
        def_mag = deformation[i]
        print(f"{i:<6} {x:<15.4f} {y:<15.4f} {ux:<15.6e} {uy:<15.6e} {def_mag:<18.6e}")

    print("\n" + "="*80)
    print("Creating comparison plot of original mesh and deformed mesh...")
    print("="*80 + "\n")
        # ---------- Max / Min deformation ----------
    max_def = np.max(deformation)
    min_def = np.min(deformation)

    max_node = np.argmax(deformation)
    min_node = np.argmin(deformation)

    print("\n" + "="*80)
    print("DEFORMATION SUMMARY")
    print("="*80)
    print(f"Maximum deformation : {max_def:.6e} m  (Node {max_node})")
    print(f"Minimum deformation : {min_def:.6e} m  (Node {min_node})")
    print("="*80 + "\n")
    # ---------- Plot ----------
    domain.topology.create_connectivity(tdim, 0)
    dofmap = domain.geometry.dofmap
    num_cells = domain.topology.index_map(tdim).size_local

    fig, ax = plt.subplots(figsize=(8,6))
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
    plt.savefig("elasticity_coordinate_mapping.png", dpi=150)
    plt.close()
#:: Save displacement to XDMF

with XDMFFile(MPI.COMM_WORLD, "results.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    uh.name = "displacement"
    xdmf.write_function(uh)

    

