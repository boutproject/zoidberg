"""Recast a structured BOUT++ tokamak grid for the shiftedcell parallel transform

A structured grid (for example from hypnotoad) stores its cells (x, y) in
field-line order along y, and BOUT++ connects its regions (core, private
flux region, scrape-off layer) by the topology indices ``ixseps1``,
``jyseps1_1``, ``jyseps2_1``, ``jyseps1_2`` and ``jyseps2_2``.
:func:`recast` writes the same cells as a list along x (y of size 1 or 2), each
with its neighbours along the magnetic field and the toroidal angle by which
the field line advances to them, for ``[mesh:paralleltransform]``
``type = shiftedcell`` (see the BOUT++ manual, "Shifted metric on cells").
Fields keep their structured z, so nothing in the file grows with nz.

Grid variables written, for ``<dir>`` in ``forward`` and ``backward``:

``pmap_<dir>_x``, ``pmap_<dir>_y``
    Global x index of the neighbour in the new grid, which has no x guard
    cells (run with ``MXG = 0``), and its y index. At a target
    ``pmap_<dir>_x = nx``: an outer boundary, which the default y boundary
    iterator visits.
``pmap_<dir>_dzeta``
    Toroidal angle by which the field line advances to the neighbour:
    ``zShift(neighbour) - zShift(cell)``, plus ``ShiftAngle`` where the
    field line crosses the core's branch cut.
``<dir>_<component>``
    The metric at the neighbour (the cell's own at a target), for the
    components in :data:`SLICED` that the grid has. BOUT++ reads these
    with 3D metrics. With ``myg = 2`` also ``<dir>_<component>_2``, the
    metric two steps along the field (at the last cell before a target).
``xmap_inner_x``, ``xmap_inner_y``, ``xmap_outer_x``, ``xmap_outer_y``
    Position of the neighbour at x - 1 and at x + 1 of the structured grid
    (same y, as BOUT++ connects the regions in x), -1 where there is none.
``By``, ``By_cell_ylow``, ``By_cell_yhigh``, ``g_22_cell_ylow``, ``g_22_cell_yhigh``
    The y faces, which BOUT++ reads from the grid on FCI-like meshes. By at
    the cell (``By``, or else ``Bxy``) and at the faces gives the area of
    each face, here that of the field-aligned mesh: the mean of
    J / sqrt(g_22) dx dz of the two cells. g_22 at the faces is chosen so
    that the flux K (area) (difference across the face) / (dy sqrt(g_22)),
    with dy of the cell, equals that of the field-aligned
    ``FV::Div_par_K_Grad_par``, K J / g_22 (difference) / dy with the
    means of J, g_22 and dy of the two cells. Written if the grid has
    ``J``, ``g_22`` and ``dy``.

Every other variable with dimensions (x, y, ...) is written for each cell;
``d2x`` is zero (index x has no meaning in the new grid) and so is ``d2y``
unless the grid has it; ``ShiftAngle`` is zero (the twist is part of the
angles). The x guard cells of the structured grid and its topology indices
are left out. Only single null (and limiter or closed) grids without y
boundary cells are supported.

BOUT++ needs at least as many cells in y as y guard cells. For runs with
two y guard cells (``MYG = 2``, two parallel slices in each direction)
``recast(..., myg=2)`` stores the cells in two rows: cell number ``u`` of the
list is at ``(x, y) = (u // 2, u % 2)``. Grids for ``MYG = 1`` also run with
``MYG = 0`` (no parallel slices).
"""

import numpy as np

#: Metric components that BOUT++ reads in the parallel slices
SLICED = ("g_11", "g_22", "g_33", "g_13", "g11", "g22", "g33", "g13", "dy", "Bxy")

#: Integers that describe the structured topology (not written)
TOPOLOGY = ("ixseps1", "ixseps2", "jyseps1_1", "jyseps2_1", "jyseps1_2", "jyseps2_2")
TOPOLOGY += ("ny_inner", "y_boundary_guards")


def single_null_neighbours(topology, zshift, shift_angle, step):
    """For each cell (x, y) of a single-null grid: the y index of its
    neighbour along y + step in BOUT++'s topology (-1 at a target), and the
    toroidal angle the field line advances to it.

    Inside the separatrix (x < ixseps1) the inner leg (y <= jyseps1_1) and
    the outer leg (y > jyseps2_2) join below the X-point, and the core in
    between is closed, crossing the branch cut between its last and first
    cell; outside, the field lines run from y = 0 to the last y.
    """
    nx, ny = zshift.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    inside = x < topology["ixseps1"]
    first, last = topology["jyseps1_1"] + 1, topology["jyseps2_2"]
    core = inside & (y >= first) & (y <= last)
    neighbour = y + step
    if step == 1:
        cut = core & (y == last)
        neighbour[cut] = first
        neighbour[inside & (y == first - 1)] = last + 1
    else:
        cut = core & (y == first)
        neighbour[cut] = last
        neighbour[inside & (y == last + 1)] = first - 1
    target = (neighbour < 0) | (neighbour >= ny)
    neighbour = np.where(target, -1, neighbour)
    twist = np.where(cut, step * shift_angle[x], 0.0)
    dzeta = zshift[x, np.maximum(neighbour, 0)] - zshift + twist
    return neighbour, np.where(target, 0.0, dzeta)


def recast(source, target, mxg=2, seed=None, myg=1):
    """Write the grid ``source`` as a list of cells for shiftedcell to ``target``.

    Parameters
    ----------
    source, target : str or Path
        Structured BOUT++ grid file, and the file to write
    mxg : int
        Number of x guard cells in ``source`` (left out)
    seed : int, optional
        If given, store the cells in a random order from this seed (the
        result must not depend on the order)
    myg : int
        Number of y guard cells the grid will be run with (0, 1 or 2): with
        2 the cells are stored in two rows and the metric two steps along
        the field is written too

    Returns
    -------
    xs, ys : numpy arrays
        Structured (x, y) indices of the cells in the order stored
    """
    from netCDF4 import Dataset

    with Dataset(source) as d:
        v = d.variables
        nx, ny = int(v["nx"][...]), int(v["ny"][...])
        topology = {
            k: int(v[k][...]) if k in v else default
            for k, default in (
                ("ixseps1", nx),
                ("jyseps1_1", -1),
                ("jyseps2_1", ny // 2),
                ("jyseps1_2", ny // 2),
                ("jyseps2_2", ny - 1),
                ("y_boundary_guards", 0),
            )
        }
        if topology["jyseps2_1"] != topology["jyseps1_2"]:
            raise NotImplementedError("shiftedcell.recast supports single null only")
        if topology["y_boundary_guards"] != 0:
            raise NotImplementedError(
                "shiftedcell.recast needs a grid without y boundary cells"
            )
        zshift = np.asarray(v["zShift"][...], dtype=float)
        shift_angle = (
            np.asarray(v["ShiftAngle"][...], dtype=float)
            if "ShiftAngle" in v
            else np.zeros(nx)
        )
        fields = [
            var
            for name, var in v.items()
            if var.dimensions[:2] == ("x", "y") and name not in TOPOLOGY
        ]
        cell_values = {var.name: np.asarray(var[...]) for var in fields}
        # The dimensions after (x, y), such as z for 3D fields
        trailing = max((var.dimensions[2:] for var in fields), key=len, default=())
        scalars = {
            name: var[...]
            for name, var in v.items()
            if var.ndim == 0 and name not in TOPOLOGY + ("nx", "ny")
        }
        attributes = {name: d.getncattr(name) for name in d.ncattrs()}
        sizes = {name: len(d.dimensions[name]) for name in trailing}

    # The interior cells, in structured order or shuffled
    xs, ys = np.meshgrid(np.arange(mxg, nx - mxg), np.arange(ny), indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    if seed is not None:
        order = np.random.default_rng(seed).permutation(len(xs))
        xs, ys = xs[order], ys[order]
    if myg not in (0, 1, 2):
        raise ValueError(f"myg must be 0, 1 or 2, not {myg}")
    rows = max(myg, 1)
    ncells = len(xs)
    if ncells % rows != 0:
        raise ValueError(f"{ncells} cells cannot be stored in {rows} rows")
    columns = ncells // rows
    position = np.full((nx, ny), -1)
    position[xs, ys] = np.arange(ncells)

    values = {name: value[xs, ys] for name, value in cell_values.items()}
    # Without x guard cells BOUT++ cannot difference dx or dy itself
    values["d2x"] = np.zeros(ncells)
    values.setdefault("d2y", np.zeros(ncells))
    faces = all(name in cell_values for name in ("J", "g_22", "dy"))
    if faces:
        g_22 = cell_values["g_22"]
        jxz = cell_values["J"] / np.sqrt(g_22)
        by = cell_values.get("By", cell_values.get("Bxy", np.ones(g_22.shape)))
        values["By"] = by[xs, ys]
    for name, step, face in (("forward", 1, "yhigh"), ("backward", -1, "ylow")):
        along, dzeta = single_null_neighbours(topology, zshift, shift_angle, step)
        neighbour = along[xs, ys]
        at_target = neighbour < 0
        other = position[xs, np.maximum(neighbour, 0)]
        # Cell number u of the list is stored at (u // rows, u % rows)
        values[f"pmap_{name}_x"] = np.where(at_target, columns, other // rows)
        values[f"pmap_{name}_y"] = np.where(at_target, 0, other % rows)
        values[f"pmap_{name}_dzeta"] = dzeta[xs, ys]
        # y of the neighbour, the cell's own at a target
        there = np.where(at_target, ys, neighbour)
        # y two steps along the field, the last cell reached before a target
        second = along[xs, there]
        second = np.where(at_target | (second < 0), there, second)
        for component in SLICED:
            if component in cell_values:
                values[f"{name}_{component}"] = cell_values[component][xs, there]
                if myg == 2:
                    values[f"{name}_{component}_2"] = cell_values[component][xs, second]
        if faces:
            # The y faces, such that BOUT++'s operators for FCI-like meshes
            # give what its field-aligned operators give. The area of a face
            # is the mean of J / sqrt(g_22) dx dz of the two cells; BOUT++
            # takes it from By at the cell and at the face. The gradient
            # across a face is the difference of the two cells divided by
            # dy sqrt(g_22_face) of the cell, and the field-aligned heat flux
            # is K J / g_22 times the difference over dy, with the means of
            # J, g_22 and dy of the two cells: g_22 at the face is chosen so
            # that the two agree (each cell has its own value for a face)
            mean = 0.5 * (jxz[xs, ys] + jxz[xs, there])
            values[f"By_cell_{face}"] = by[xs, ys] * jxz[xs, ys] / mean
            jacobian = 0.5 * (cell_values["J"][xs, ys] + cell_values["J"][xs, there])
            g_22_mean = 0.5 * (g_22[xs, ys] + g_22[xs, there])
            dy = cell_values["dy"]
            dy_ratio = 0.5 * (dy[xs, ys] + dy[xs, there]) / dy[xs, ys]
            root = mean * dy_ratio * g_22_mean / jacobian
            values[f"g_22_cell_{face}"] = root**2

    # The neighbours across the flux surfaces (x guard cells are not stored)
    for name, step in (("inner", -1), ("outer", 1)):
        there = xs + step
        inside = (there >= 0) & (there < nx)
        other = np.where(inside, position[np.clip(there, 0, nx - 1), ys], -1)
        values[f"xmap_{name}_x"] = np.where(other < 0, -1, other // rows)
        values[f"xmap_{name}_y"] = np.where(other < 0, 0, other % rows)

    with Dataset(target, "w") as d:
        d.createDimension("x", columns)
        d.createDimension("y", rows)
        for name, size in sizes.items():
            d.createDimension(name, size)
        attributes["parallel_transform"] = "shiftedcell"
        for name, value in attributes.items():
            d.setncattr(name, value)
        for name, value in (("nx", columns), ("ny", rows)):
            d.createVariable(name, "i4")[...] = value
        for name, value in scalars.items():
            d.createVariable(name, np.asarray(value).dtype)[...] = value
        d.createVariable("ShiftAngle", "f8", ("x",))[...] = np.zeros(columns)
        for name, value in values.items():
            # Cell number u of the list is at (x, y) = (u // rows, u % rows).
            # BOUT++ reads grid fields as doubles (also the neighbour indices)
            dims = ("x", "y") + trailing[: np.ndim(value) - 1]
            shape = (columns, rows) + np.shape(value)[1:]
            d.createVariable(name, "f8", dims)[...] = np.reshape(value, shape)
    return xs, ys
