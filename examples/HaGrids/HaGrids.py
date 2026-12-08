import os

import matplotlib.pyplot as plt
import numpy as np
import scipy
import zoidberg as zb
from zoidberg.field import MagneticField as MF
from zoidberg.smooth import smooth

script_path = os.path.dirname(os.path.abspath(__file__))

# %% Magnetic field, reproduced from https://github.com/sergeiomakarov-dev/hagrids/blob/main/magnetic_feild_calculation.py


def Br_perturbation(
    r,
    vartheta,
    varphi,
    m,
    A,
    iota_res,
    R,
    varepsilon,
    psi_0,
    B0,
    k=1.0,
    flag_type_A_fun=0,
    flag_toroildal=1,
):
    """
    Calculate the radial component of the magnetic field perturbation (Br_pert).

    Parameters:
        r (float): Radial coordinate.
        vartheta (float): Poloidal angular coordinate (in radians).
        varphi (float): Toroidal angular coordinate (in radians).
        m (int): Mode number.
        A (float): Amplitude of perturbation.
        iota_res (float): Resonant iota parameter.
        R (float): Effective major radius.
        varepsilon (float): Inverse aspect ratio (r / R0).
        psi_0 (float): Resonant flux value.
        B0 (float): Base magnetic field.
        k (float): Scaling factor for perturbation.
        flag_type_A_fun (int): Type of perturbation function (0 or 1).
        flag_toroildal (int): 0 (uniform toroidal field) or 1 (geometry-modified field).

    Returns:
        float: Radial perturbation component (Br_pert).
    """
    base_factor = m * A / (2 * np.pi * r * R)
    if flag_toroildal == 0:
        phase = m * (vartheta - iota_res * varphi)

        if flag_type_A_fun == 0:
            Br_pert = base_factor * np.sin(phase)
        elif flag_type_A_fun == 1:
            extended_factor = base_factor * (1 - k + k * (np.pi * r**2 * B0) / psi_0)
            Br_pert = extended_factor * np.sin(phase)
        else:
            raise ValueError("Invalid value for flag_type_A_fun. Must be 0 or 1.")
    elif flag_toroildal == 1:
        phase = m * (vartheta - varepsilon * np.sin(vartheta) - iota_res * varphi)

        if flag_type_A_fun == 0:
            Br_pert = base_factor * np.sin(phase) - varepsilon * np.cos(
                vartheta
            ) * base_factor * np.sin(phase)
        elif flag_type_A_fun == 1:
            extended_factor = base_factor * (1 - k + k * (np.pi * r**2 * B0) / psi_0)
            Br_pert = extended_factor * np.sin(phase) - varepsilon * np.cos(
                vartheta
            ) * extended_factor * np.sin(phase)
        else:
            raise ValueError("Invalid value for flag_type_A_fun. Must be 0 or 1.")
    else:
        raise ValueError("Invalid value for flag_toroildal. Must be 0 or 1.")
    return Br_pert


def Bvartheta_perturbation(
    r,
    vartheta,
    varphi,
    m,
    A,
    iota_res,
    R,
    varepsilon,
    psi_0,
    B0,
    k=1.0,
    flag_type_A_fun=0,
    flag_toroildal=1,
):
    """
    Calculate the poloidal component of the magnetic field perturbation (Bvartheta_pert).

    Parameters:
        Same as `Br_perturbation`.

    Returns:
        float: Poloidal perturbation component (Bvartheta_pert).
    """
    base_factor = m * A / (2 * np.pi * r * R)
    if flag_toroildal == 0:
        phase = m * (vartheta - iota_res * varphi)

        if flag_type_A_fun == 0:
            Bvartheta_pert = 0
        elif flag_type_A_fun == 1:
            additional_term = (
                (A / (2 * np.pi * r * R))
                * (k * (2 * np.pi * r * B0) / psi_0)
                * np.cos(phase)
            )
            Bvartheta_pert = additional_term
        else:
            raise ValueError("Invalid value for flag_type_A_fun. Must be 0 or 1.")
    elif flag_toroildal == 1:
        phase = m * (vartheta - varepsilon * np.sin(vartheta) - iota_res * varphi)

        if flag_type_A_fun == 0:
            Bvartheta_pert = varepsilon * np.sin(vartheta) * base_factor * np.sin(phase)
        elif flag_type_A_fun == 1:
            extended_factor = base_factor * (1 - k + k * (np.pi * r**2 * B0) / psi_0)
            additional_term = (
                (A / (2 * np.pi * r * R))
                * (k * (2 * np.pi * r * B0) / psi_0)
                * np.cos(phase)
            )
            Bvartheta_pert = (
                varepsilon * np.sin(vartheta) * extended_factor * np.sin(phase)
                + additional_term
            )
        else:
            raise ValueError("Invalid value for flag_type_A_fun. Must be 0 or 1.")
    else:
        raise ValueError("Invalid value for flag_toroildal. Must be 0 or 1.")
    return Bvartheta_pert


def magnetic_field_components(
    r,
    vartheta,
    varphi,
    B0,
    R0,
    iota_a=0.3,
    iota_b=0.7,
    m=5,
    m1=5,
    m2=5,
    m3=5,
    iota_res=1,
    iota_res1=1,
    iota_res2=1,
    iota_res3=1,
    A=0.0,
    A1=0.0,
    A2=0.0,
    A3=0.0,
    k=1.0,
    A_arr=(),
    m_arr=(),
    iota_res_arr=(),
    flag_form=0,
    flag_toroildal=1,
    flag_type_A_fun=0,
):
    """
    Compute the magnetic field components (Br, Bvartheta, Bvarphi).

    Parameters:
        r (float): Radial coordinate.
        vartheta (float): Poloidal angular coordinate (in radians).
        varphi (float): Toroidal angular coordinate (in radians).
        B0 (float): Base magnetic field.
        R0 (float): Reference major radius.
        iota_a, iota_b (float): Coefficients for iota profile.
        m, m1, m2, m3 (int): Mode numbers for perturbations.
        iota_res, iota_res1, iota_res2, iota_res3 (float): Resonant iota parameters.
        A, A1, A2, A3 (float): Amplitudes of perturbations.
        k (float): Scaling factor for perturbations.
        A_arr, m_arr, iota_res_arr (sequence): Amplitudes, mode numbers and resonant iota of
            the additional perturbations (A_list, m_list, n_list of the input), used if flag_form = 2.
        flag_form (int): Perturbation set: 0 the single perturbation (m, A); 1 the perturbations
            (m1, A1), (m2, A2), (m3, A3); 2 the perturbation (m1, A1) plus the additional
            perturbations A_arr, m_arr, iota_res_arr.
        flag_toroildal (int): 0 (uniform toroidal field) or 1 (geometry-modified field).
        flag_type_A_fun (int): Type of perturbation function (0 or 1).

    Returns:
        tuple: Magnetic field components (Br, Bvartheta, Bvarphi).
    """
    if flag_form not in [0, 1, 2]:
        raise ValueError("Invalid value for flag_form. Must be 0, 1 or 2.")
    if flag_form == 2 and not (len(A_arr) == len(m_arr) == len(iota_res_arr)):
        raise ValueError("A_arr, m_arr and iota_res_arr must have the same length.")
    if flag_toroildal not in [0, 1]:
        raise ValueError("Invalid value for flag_toroildal. Must be 0 or 1.")

    varepsilon = r / R0
    R = R0 * (1 + varepsilon * np.cos(vartheta))
    iota_profile_r = iota_a * B0 * np.pi * r**2 + iota_b

    psi_0 = (iota_res - iota_b) / iota_a
    psi_01 = (iota_res1 - iota_b) / iota_a
    psi_02 = (iota_res2 - iota_b) / iota_a
    psi_03 = (iota_res3 - iota_b) / iota_a

    Br = 0
    Bvartheta = varepsilon * B0 / (1 + varepsilon * np.cos(vartheta)) * iota_profile_r
    if flag_toroildal == 0:
        Bvarphi = B0
    elif flag_toroildal == 1:
        Bvarphi = B0 * (1 - varepsilon * np.cos(vartheta))
    else:
        raise ValueError("Invalid value for flag_toroildal. Must be 0 or 1.")

    # Add perturbations based on flag_form
    if flag_form == 0:
        # Add the 1st perturbation
        Br += Br_perturbation(
            r,
            vartheta,
            varphi,
            m,
            A,
            iota_res,
            R,
            varepsilon,
            psi_0,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
        Bvartheta += Bvartheta_perturbation(
            r,
            vartheta,
            varphi,
            m,
            A,
            iota_res,
            R,
            varepsilon,
            psi_0,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
    elif flag_form == 1:
        # Add the 1st perturbation
        Br += Br_perturbation(
            r,
            vartheta,
            varphi,
            m1,
            A1,
            iota_res1,
            R,
            varepsilon,
            psi_01,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
        # Add the 2nd perturbation
        Br += Br_perturbation(
            r,
            vartheta,
            varphi,
            m2,
            A2,
            iota_res2,
            R,
            varepsilon,
            psi_02,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
        # Add the 3nd perturbation
        Br += Br_perturbation(
            r,
            vartheta,
            varphi,
            m3,
            A3,
            iota_res3,
            R,
            varepsilon,
            psi_03,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )

        # Add the 1st perturbation
        Bvartheta += Bvartheta_perturbation(
            r,
            vartheta,
            varphi,
            m1,
            A1,
            iota_res1,
            R,
            varepsilon,
            psi_01,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
        # Add the 2nd perturbation
        Bvartheta += Bvartheta_perturbation(
            r,
            vartheta,
            varphi,
            m2,
            A2,
            iota_res2,
            R,
            varepsilon,
            psi_02,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
        # Add the 3nd perturbation
        Bvartheta += Bvartheta_perturbation(
            r,
            vartheta,
            varphi,
            m3,
            A3,
            iota_res3,
            R,
            varepsilon,
            psi_03,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
    elif flag_form == 2:
        # Add the 1st perturbation
        Br += Br_perturbation(
            r,
            vartheta,
            varphi,
            m1,
            A1,
            iota_res1,
            R,
            varepsilon,
            psi_01,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
        Bvartheta += Bvartheta_perturbation(
            r,
            vartheta,
            varphi,
            m1,
            A1,
            iota_res1,
            R,
            varepsilon,
            psi_01,
            B0,
            k=k,
            flag_type_A_fun=flag_type_A_fun,
            flag_toroildal=flag_toroildal,
        )
        # Add the additional perturbations
        for m_i, A_i, iota_res_i in zip(m_arr, A_arr, iota_res_arr):
            psi_0i = (iota_res_i - iota_b) / iota_a
            Br += Br_perturbation(
                r,
                vartheta,
                varphi,
                m_i,
                A_i,
                iota_res_i,
                R,
                varepsilon,
                psi_0i,
                B0,
                k=k,
                flag_type_A_fun=flag_type_A_fun,
                flag_toroildal=flag_toroildal,
            )
            Bvartheta += Bvartheta_perturbation(
                r,
                vartheta,
                varphi,
                m_i,
                A_i,
                iota_res_i,
                R,
                varepsilon,
                psi_0i,
                B0,
                k=k,
                flag_type_A_fun=flag_type_A_fun,
                flag_toroildal=flag_toroildal,
            )
    else:
        raise ValueError("Invalid value for flag_form. Must be 0, 1 or 2.")

    return Br, Bvartheta, Bvarphi


# %% Zoidberg-compatible field class


class Islanddivertor(MF):
    def __init__(
        self,
        B0,
        R0,
        iota_a=0.3,
        iota_b=0.7,
        m=5,
        m1=5,
        m2=5,
        iota_res=1,
        iota_res1=1,
        iota_res2=1,
        A=0.0,
        A1=0.0,
        A2=0.0,
        flag_form=1,
        Lz=2.0 * np.pi,
        r_shift=0.0,
        R1=0.0,
        k=1.0,
        flag_toroidal=1,
        flag_type_A_fun=1,
    ):
        self.B0 = float(B0)
        self.R0 = float(R0)
        self.R1 = float(R1)
        self.iota_a = float(iota_a)
        self.iota_b = float(iota_b)
        self.m = m
        self.m1 = m1
        self.m2 = m2
        self.iota_res = iota_res
        self.iota_res1 = iota_res1
        self.iota_res2 = iota_res2
        self.A = A
        self.A1 = A1
        self.A2 = A2
        self.flag_form = flag_form
        self.xcenter = self.R0
        self.tmp = []
        self.Lz = Lz
        self.r_shift = r_shift
        self.k = k
        self.flag_toroidal = flag_toroidal
        self.flag_type_A_fun = flag_type_A_fun

    def calc_coordinates(self, x, z, phi):

        theta = np.arctan2(z, x - self.xcenter)
        r = np.sqrt((x - self.R0) ** 2 + z**2)
        # r = np.sqrt((x - (self.R0 + self.R1 * np.cos(theta)))**2 + (z - self.R1 * np.sin(theta))**2)  # radial distance from tube center
        r = r - self.R1
        phi_angle = 2.0 * np.pi * phi / self.Lz

        return r, theta, phi_angle

    def Rfunc(self, x, z, phi):
        _r, _theta, _phi_angle = self.calc_coordinates(x, z, phi)
        return x

    def Bxfunc(self, x, z, phi):
        r, theta, phi_angle = self.calc_coordinates(x, z, phi)
        B_r, B_theta, _B_phi = magnetic_field_components(
            r,
            theta,
            phi_angle,
            self.B0,
            self.R0,
            iota_a=self.iota_a,
            iota_b=self.iota_b,
            m=self.m,
            m1=self.m1,
            m2=self.m2,
            iota_res=self.iota_res,
            iota_res1=self.iota_res1,
            iota_res2=self.iota_res2,
            A=self.A,
            A1=self.A1,
            A2=self.A2,
            flag_form=self.flag_form,
            k=self.k,
            flag_toroildal=self.flag_toroidal,
            flag_type_A_fun=self.flag_type_A_fun,
        )
        return B_r * np.cos(theta) - B_theta * np.sin(theta)

    def Byfunc(self, x, z, phi):
        r, theta, phi_angle = self.calc_coordinates(x, z, phi)

        _B_r, _B_theta, B_phi = magnetic_field_components(
            r,
            theta,
            phi_angle,
            self.B0,
            self.R0,
            iota_a=self.iota_a,
            iota_b=self.iota_b,
            m=self.m,
            m1=self.m1,
            m2=self.m2,
            iota_res=self.iota_res,
            iota_res1=self.iota_res1,
            iota_res2=self.iota_res2,
            A=self.A,
            A1=self.A1,
            A2=self.A2,
            flag_form=self.flag_form,
            k=self.k,
            flag_toroildal=self.flag_toroidal,
            flag_type_A_fun=self.flag_type_A_fun,
        )
        return B_phi

    def Bzfunc(self, x, z, phi):
        r, theta, phi_angle = self.calc_coordinates(x, z, phi)

        B_r, B_theta, _B_phi = magnetic_field_components(
            r,
            theta,
            phi_angle,
            self.B0,
            self.R0,
            iota_a=self.iota_a,
            iota_b=self.iota_b,
            m=self.m,
            m1=self.m1,
            m2=self.m2,
            iota_res=self.iota_res,
            iota_res1=self.iota_res1,
            iota_res2=self.iota_res2,
            A=self.A,
            A1=self.A1,
            A2=self.A2,
            flag_form=self.flag_form,
            k=self.k,
            flag_toroildal=self.flag_toroidal,
            flag_type_A_fun=self.flag_type_A_fun,
        )
        return B_r * np.sin(theta) + B_theta * np.cos(theta)

    def B_total(self, x, z, phi):
        r, theta, phi_angle = self.calc_coordinates(x, z, phi)

        B_r, B_theta, B_phi = magnetic_field_components(
            r,
            theta,
            phi_angle,
            self.B0,
            self.R0,
            iota_a=self.iota_a,
            iota_b=self.iota_b,
            m=self.m,
            m1=self.m1,
            m2=self.m2,
            iota_res=self.iota_res,
            iota_res1=self.iota_res1,
            iota_res2=self.iota_res2,
            A=self.A,
            A1=self.A1,
            A2=self.A2,
            flag_form=self.flag_form,
            k=self.k,
            flag_toroildal=self.flag_toroidal,
            flag_type_A_fun=self.flag_type_A_fun,
        )
        return np.sqrt(B_r**2 + B_theta**2 + B_phi**2)


# %% Create an example field


def calc_divertortheta(x, z, x0=0.0):
    theta = np.array(np.arctan2(z, x - x0))
    theta[theta < 0.0] += 2.0 * np.pi
    return theta


def nmm_parser(file):
    with open(file, "r") as readfile:
        content = readfile.readlines()
    n_phi, n_linepoints, _, _, _ = np.array(content[0].split(), dtype=np.float64)
    n_phi = int(n_phi)
    n_linepoints = int(n_linepoints)

    all_points = np.zeros((n_phi, n_linepoints, 2))
    point_phi = np.zeros(n_phi)
    for i in range(n_phi):
        test = np.array(content[1 + i * (n_linepoints + 1)].split(), dtype=np.float64)[
            0
        ]
        point_phi[i] = test
        for j in range(n_linepoints):
            index = 2 + i * (n_linepoints + 1) + j
            q1, q2 = np.array(content[index].split(), dtype=np.float64)
            all_points[i, j, 0] = q1 / 100.0
            all_points[i, j, 1] = q2 / 100.0
    return point_phi, all_points


def full_square_from_line(R, Z):
    R = np.array(R)
    Z = np.array(Z)

    points = np.column_stack((R, Z))

    # --- Find endpoints (farthest apart) ---
    max_dist = 0
    idx1, idx2 = 0, 1

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            dist = np.linalg.norm(points[i] - points[j])
            if dist > max_dist:
                max_dist = dist
                idx1, idx2 = i, j

    P1 = points[idx1]
    P2 = points[idx2]
    L = max_dist

    # --- Direction vector ---
    dR = P2[0] - P1[0]
    dZ = P2[1] - P1[1]

    # --- Unit perpendicular ---
    nR = -dZ / L
    nZ = dR / L

    # --- Opposite side (top) ---
    R_top = R + L * nR
    Z_top = Z + L * nZ

    # --- Left and Right sides ---
    N = len(R)
    R_left = np.linspace(P1[0], P1[0] + L * nR, N)
    Z_left = np.linspace(P1[1], P1[1] + L * nZ, N)

    R_right = np.linspace(P2[0], P2[0] + L * nR, N)
    Z_right = np.linspace(P2[1], P2[1] + L * nZ, N)

    # --- Full boundary (ordered counterclockwise) ---
    R_full = np.concatenate(
        [
            R,  # bottom
            R_right[1:],  # right side
            R_top[::-1][1:],  # top reversed
            R_left[::-1][1:],  # left reversed
        ]
    )

    Z_full = np.concatenate([Z, Z_right[1:], Z_top[::-1][1:], Z_left[::-1][1:]])

    return R_full, Z_full


def get_inner_outer(lines1, lines2, io):
    if lines2 is None:
        return lines1
    import shapely.geometry as sg

    out = []
    for l1, l2 in zip(lines1, lines2):
        if isinstance(l1, zb.rzline.RZline):
            l1 = np.array([l1.R, l1.Z]).T
        else:
            l1 = l1.T
        if isinstance(l2, zb.rzline.RZline):
            l2 = np.array([l2.R, l2.Z]).T
        else:
            l2 = l2.T
        nz = len(l1)
        if nz != len(l2):
            nz = None

        ps = []
        for li in l1, l2:
            try:
                pi = sg.Polygon(li)
                assert pi.is_valid
            except:  # noqa
                raise

            ps.append(pi)
        p1, p2 = ps

        try:
            if io == True:
                res = p1.intersection(p2)
            elif io == False:
                res = p1.union(p2)
            elif io == "subtract":
                res = p1.difference(p2)

            if isinstance(res, sg.MultiPolygon):
                plt.plot(*l1.T)
                plt.plot(*l2.T)
                res = list(res)
                best = None
                for r in res:
                    plt.plot(*np.array(r.exterior.coords).T, label=r.area)
                    if best is None or r.area > best.area:
                        best = r
                plt.legend()
                plt.show()
                res = best
            newrz = res.exterior.coords
        except:
            plt.plot(*l1.T, "x-", label="l1")
            plt.plot(*l2.T, "x-", label="l2")
            plt.legend()
            plt.show()
            raise

        line = zb.rzline.line_from_points(
            *np.array(newrz).T, spline_order=1, is_sorted=True
        )
        if nz:
            line = line.equallySpaced(n=nz)
        out.append(line)
    return out


def get_outer(lines1, lines2):
    return get_inner_outer(lines1, lines2, False)


def get_inner(lines1, lines2):
    return get_inner_outer(lines1, lines2, True)


class Markarov_grid:
    def __init__(
        self,
        Rmaj,
        B0,
        m,
        n,
        iota_res,
        r0,
        iota_b_input,
        A,
        flag_toroidal,
        nx,
        ny,
        nz,
        flag_form=0,
        A1=0.0,
        iota_res1=1.0,
        flag_type_A_fun=0,
        symmetry=5,
    ):
        """


        Parameters
        ----------
        Rmaj : Float
            Major radius in meters.
        B0 : Float
            Backgroud toroidal field in Tesla.
        m : Int
            Poloidal mode number. Equals number of islands.
        n : Int
            Toroidal mode number.
        iota_res : Float
            Iota of resonance.
        r0 : Float
            Radius at which the resonance should appear.
        iota_b_input : Float
            Constant iota at the center of the axis. Quadratic term is calculated by the constraint of the resonance.
        A : Float
            Amplitude of the perturbation. Sets island size and field line pitch of islands.

        Returns
        -------
        None.

        """
        self.Rmaj = Rmaj
        self.B0 = B0
        self.m = m
        self.n = n
        self.iota_res = iota_res
        self.r0 = r0
        self.iota_b_input = iota_b_input
        self.iota_a_input = (self.iota_res - self.iota_b_input) / (
            np.pi * self.B0 * self.r0**2
        )
        self.A = A

        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.flag_toroidal = flag_toroidal

        self.flag_form = int(flag_form)
        self.A1 = A1
        self.iota_res1 = iota_res1
        self.flag_type_A_fun = flag_type_A_fun
        self.symmetry = symmetry

    def calc_magnetic_field(self):
        self.magnetic_field = Islanddivertor(
            B0=self.B0,
            R0=self.Rmaj,
            A=self.A,
            m=self.m,
            iota_res=self.iota_res,
            iota_a=self.iota_a_input,
            iota_b=self.iota_b_input,
            Lz=2.0 * np.pi,
            flag_toroidal=self.flag_toroidal,
            A1=self.A1,
            iota_res1=self.iota_res1,
            flag_form=self.flag_form,
            flag_type_A_fun=self.flag_type_A_fun,
        )

    def poincare(
        self,
        revs,
        nums,
        maxx,
        minn,
        splits,
        nplot=1,
        nover=50,
        symmetry=1,
        scatter=True,
        plotting=True,
        rtol=1e-9,
        hmax=0.0,
        atol=1e-9,
        z0=0.0,
    ):
        """


        Parameters
        ----------
        revs : Int
            Number of revisions around the period.
        nums : Int
            Number of radially different lines for the plot.
        maxx : Float
            Maximum radius of the field line tracer starts.
        minn : Float
            Minumum radius of the field line tracer starts.
        splits : Int
            Number of splits for the field line tracer. Higher number means more poloidally seperate starting positions.
        nplot : Int, optional
            Number of poloidal planes to plot. The default is 1.
        nover : Int, optional
            Stability parameters. The default is 50.
        symmetry : Int, optional
            Symmetry parameter. 1 means around the period once, 5 means 5 fold symmetry in toroidal direction. The default is 1.

        Returns
        -------
        None.

        """
        offset = maxx + 0.1
        xx = np.zeros((splits, nums))
        rr = np.linspace(minn, maxx, nums)
        zz = np.zeros((splits, nums)) + z0
        for i in range(splits):
            for j in range(nums):
                theta = 2.0 * np.pi / splits * (i)  # +1.0*np.pi/m
                xx[i, j] = rr[j] * np.cos(theta) + self.Rmaj
                zz[i, j] = rr[j] * np.sin(theta)
        self.xx = xx.reshape(splits * nums)
        self.zz = zz.reshape(splits * nums)

        result_1, _ = zb.fieldtracer.trace_poincare(
            self.magnetic_field,
            xpos=self.xx,
            zpos=self.zz,
            yperiod=2.0 * np.pi / symmetry,
            nplot=nplot,
            y_slices=None,
            revs=revs,
            nover=nover,
        )
        self.poincaredata = result_1
        if plotting == True:
            if scatter:
                for k in range(nplot):
                    _, ax = plt.subplots(dpi=400)
                    for i in range(result_1.shape[2]):
                        ax.scatter(
                            result_1[:, k, i, 0],
                            result_1[:, k, i, 1],
                            s=1,
                            color="black",
                            edgecolors="None",
                            zorder=100,
                        )
                    ax.set_xlim(self.Rmaj - offset, self.Rmaj + offset)
                    ax.set_ylim(-offset, offset)
                    ax.grid(True)
                    ax.set_aspect("equal")
                    ax.set_xlabel("R [m]")
                    ax.set_ylabel("Z [m]")
                    plt.show()
            else:
                for k in range(nplot):
                    _fig, ax = plt.subplots(dpi=400)

                    ax.plot(result_1[:, k, :, 0], result_1[:, k, :, 1], color="black")
                    ax.set_xlim(self.Rmaj - offset, self.Rmaj + offset)
                    ax.set_ylim(-offset, offset)
                    ax.grid(True)
                    ax.set_aspect("equal")
                    ax.set_xlabel("R [m]")
                    ax.set_ylabel("Z [m]")
                    plt.show()
        return result_1

    def get_poincarepoints(self, ax, k, **kwargs):
        style = {"s": 1, "color": "black", "edgecolors": "none", "zorder": 100}
        for i in range(self.poincaredata.shape[2]):
            ax.scatter(
                self.poincaredata[:, k, i, 0],
                self.poincaredata[:, k, i, 1],
                **{**style, **kwargs},
            )

    def create_inner_line(
        self, radius, n_trace=1500, inner_pointnum=0.5, plotting=False
    ):
        result, _ = zb.fieldtracer.trace_poincare(
            self.magnetic_field,
            radius,
            0.0,
            2.0 * np.pi / self.symmetry,
            nplot=self.ny,
            y_slices=None,
            revs=int(n_trace),
            nover=50,
        )

        inner_lines = []
        for k in range(self.ny):
            xcoords = result[:, k, 0, 0]
            zcoords = result[:, k, 0, 1]

            rcoords = np.sqrt(
                (np.array(xcoords) - self.Rmaj) ** 2 + (np.array(zcoords)) ** 2
            )
            thetas = calc_divertortheta(np.array(xcoords), np.array(zcoords), self.Rmaj)
            interped = scipy.interpolate.interp1d(
                thetas, rcoords, fill_value="extrapolate", kind="linear"
            )
            newthetas = np.linspace(
                0.0, 2.0 * np.pi, int(inner_pointnum * self.nz), endpoint=False
            )
            newrads = interped(newthetas)

            newx = newrads * np.cos(newthetas) + self.Rmaj
            newz = newrads * np.sin(newthetas)
            inner_line = zb.rzline.RZline(newx, newz)
            inner_line = inner_line.equallySpaced(n=self.nz // 4)
            inner_lines.append(inner_line)
            if plotting:
                _, ax = plt.subplots()
                ax.plot(inner_line.R, inner_line.Z)
                ax.set_aspect("equal")
                plt.show()
        self.inner_lines = inner_lines
        print("Finished inner line creation")

    def create_outer_line(
        self,
        radius,
        n_trace,
        style="open",
        cutoff=1,
        bounds=1,
        bounds_find=1,
        closed_radius=6.00,
        plotting=False,
    ):
        result, _ = zb.fieldtracer.trace_poincare(
            self.magnetic_field,
            radius,
            0.0,
            2.0 * np.pi / self.symmetry,
            nplot=self.ny,
            y_slices=None,
            revs=int(n_trace),
            nover=50,
        )
        self.style = style
        outer_lines = []
        if style == "open":
            for k in range(self.ny):
                xcoords = result[:, k, 0, 0]
                zcoords = result[:, k, 0, 1]
                outer_line = zb.rzline.line_from_points(
                    xcoords, zcoords, spline_order=1, show=False
                )
                outer_line = outer_line.equallySpaced(n=self.nz // 4)

                file2 = os.path.join(script_path, "Alpha17DOWN3")
                file1 = os.path.join(script_path, "Alpha17TOP3")
                phi1, points1 = nmm_parser(file1)
                phi2, points2 = nmm_parser(file2)
                allphi = np.concatenate((phi1[:-1], phi2))
                allpoints = np.concatenate((points1[:-1], points2))

                thisphi = ((float(k) / self.ny) * (360.0 / self.symmetry)) % (
                    360.0 / 5.0
                )
                targethit = False

                if thisphi > allphi[0] and thisphi < allphi[-1]:
                    print("Hit target one")
                    int_lower_R = scipy.interpolate.interp1d(
                        allphi, allpoints[:, 0, 0]
                    )(thisphi)
                    int_lower_Z = scipy.interpolate.interp1d(
                        allphi, allpoints[:, 0, 1]
                    )(thisphi)
                    int_upper_R = scipy.interpolate.interp1d(
                        allphi, allpoints[:, -1, 0]
                    )(thisphi)
                    int_upper_Z = scipy.interpolate.interp1d(
                        allphi, allpoints[:, -1, 1]
                    )(thisphi)
                    targethit = True

                if targethit:
                    dR = int_upper_R - int_lower_R
                    dZ = int_upper_Z - int_lower_Z

                    incs = np.linspace(-10.0, 10.0, 100)

                    target_R = [int_lower_R - 10.0 * dR, int_lower_R + 10.0 * dR]
                    target_Z = [int_lower_Z - 10.0 * dZ, int_lower_Z + 10.0 * dZ]

                    target_R = int_lower_R + incs * dR
                    target_Z = int_lower_Z + incs * dZ

                    all_R, all_Z = full_square_from_line(target_R, target_Z)

                    target_line = zb.rzline.RZline(all_R, all_Z)
                    outer_line = get_inner([outer_line], [target_line])[0]
                    outer_line = outer_line.equallySpaced(n=self.nz // 4)

                    new_x, new_z = smooth(
                        outer_line.R,
                        outer_line.Z,
                        cutoff=cutoff,
                        bounds=bounds,
                        bounds_find=bounds_find,
                    )
                    outer_line = zb.rzline.RZline(new_x, new_z)
                    outer_line = outer_line.equallySpaced(n=self.nz // 4)

                outer_lines.append(outer_line)
                if plotting:
                    _fig, ax = plt.subplots()
                    ax.plot(outer_line.R, outer_line.Z)
                    ax.set_aspect("equal")
                    plt.show()

        elif style == "closed":
            for k in range(self.ny):

                def shift_theta(R, Z, dtheta, R0=0.0, Z0=0.0):
                    R, Z = np.asarray(R, dtype=float), np.asarray(Z, dtype=float)
                    rho = np.hypot(R - R0, Z - Z0)
                    theta = np.arctan2(Z - Z0, R - R0)
                    theta_new = theta + dtheta
                    R_new = R0 + rho * np.cos(theta_new)
                    Z_new = Z0 + rho * np.sin(theta_new)
                    return R_new, Z_new

                r_island, z_island = shift_theta(closed_radius, 0.0, 0.0, R0=self.Rmaj)

                result_island, _y_slices = zb.fieldtracer.trace_poincare(
                    self.magnetic_field,
                    r_island,
                    z_island,
                    2.0 * np.pi / self.symmetry,
                    nplot=self.ny,
                    y_slices=None,
                    revs=int(n_trace),
                    nover=50,
                )

                result_island = np.roll(result_island, -2, axis=0)[:: self.symmetry]

                xcoords = result[:, k, 0, 0]
                zcoords = result[:, k, 0, 1]
                outer_line = zb.rzline.line_from_points(
                    xcoords, zcoords, spline_order=1, show=False
                )
                outer_line = outer_line.equallySpaced(n=self.nz // 4)

                xcoords_island = result_island[:, k, 0, 0]
                zcoords_island = result_island[:, k, 0, 1]
                island_line = zb.rzline.line_from_points(
                    xcoords_island, zcoords_island, spline_order=1, show=False
                )
                island_line = island_line.equallySpaced(n=self.nz // 4)

                file2 = os.path.join(script_path, "Alpha17DOWN3")
                file1 = os.path.join(script_path, "Alpha17TOP3")
                phi1, points1 = nmm_parser(file1)
                phi2, points2 = nmm_parser(file2)
                allphi = np.concatenate((phi1[:-1], phi2))
                allpoints = np.concatenate((points1[:-1], points2))

                thisphi = ((float(k) / self.ny) * (360.0 / self.symmetry)) % (
                    360.0 / 5.0
                )
                targethit = False

                if thisphi > allphi[0] and thisphi < allphi[-1]:
                    print("Hit target one")
                    int_lower_R = scipy.interpolate.interp1d(
                        allphi, allpoints[:, 0, 0]
                    )(thisphi)
                    int_lower_Z = scipy.interpolate.interp1d(
                        allphi, allpoints[:, 0, 1]
                    )(thisphi)
                    int_upper_R = scipy.interpolate.interp1d(
                        allphi, allpoints[:, -1, 0]
                    )(thisphi)
                    int_upper_Z = scipy.interpolate.interp1d(
                        allphi, allpoints[:, -1, 1]
                    )(thisphi)
                    targethit = True

                if targethit:
                    dR = int_upper_R - int_lower_R
                    dZ = int_upper_Z - int_lower_Z

                    incs = np.linspace(-10.0, 10.0, 100)

                    target_R = [int_lower_R - 10.0 * dR, int_lower_R + 10.0 * dR]
                    target_Z = [int_lower_Z - 10.0 * dZ, int_lower_Z + 10.0 * dZ]

                    target_R = int_lower_R + incs * dR
                    target_Z = int_lower_Z + incs * dZ

                    all_R, all_Z = full_square_from_line(target_R, target_Z)

                    target_line = zb.rzline.RZline(all_R, all_Z)

                    target_line = get_inner_outer(
                        [target_line], [island_line], "subtract"
                    )[0]
                    # target_line = get_inner([island_line], [target_line])[0]

                    outer_line = get_inner([outer_line], [target_line])[0]
                    outer_line = outer_line.equallySpaced(n=self.nz // 4)

                    if cutoff > 0.0:
                        new_x, new_z = smooth(
                            outer_line.R,
                            outer_line.Z,
                            cutoff=cutoff,
                            bounds=bounds,
                            bounds_find=bounds_find,
                        )
                        outer_line = zb.rzline.RZline(new_x, new_z)
                        outer_line = outer_line.equallySpaced(n=self.nz // 4)

                outer_lines.append(outer_line)
                if plotting:
                    _fig, ax = plt.subplots()
                    ax.plot(outer_line.R, outer_line.Z, zorder=1000)
                    ax.plot(island_line.R, island_line.Z)
                    self.get_poincarepoints(ax, k)
                    ax.set_aspect("equal")
                    plt.show()

        elif style == "closed-baffled":
            pass
        else:
            raise ValueError(
                "Wrong style choice in the creation of the outer lines. open, closed or closed-baffled available!"
            )

        self.outer_lines = outer_lines

    def create_poloidal_grids(
        self,
        align=False,
        inner_ort=True,
        inner_maxmode=4,
        nx_inner=2,
        nx_outer=2,
        dz_relax=1.75,
        plotting=False,
    ):
        self.align = align
        self.inner_ort = inner_ort
        self.inner_maxmode = inner_maxmode
        self.nx_outer = nx_outer
        self.nx_inner = nx_inner
        self.dz_relax = dz_relax

        if self.style != "open":
            raise ValueError(
                "Only open divertors work! Closed divertor are not implemented without unstructured meshes!"
            )

        pol_grids = []

        for k in range(self.ny):
            pol_grid = zb.poloidal_grid.grid_elliptic(
                self.inner_lines[k],
                self.outer_lines[k],
                self.nx,
                self.nz,
                align=self.align,
                inner_ort=self.inner_ort,
                inner_maxmode=self.inner_maxmode,
                nx_inner=self.nx_inner,
                nx_outer=self.nx_outer,
                dz_relax=self.dz_relax,
            )
            pol_grids.append(pol_grid)
            if plotting:
                _fig, ax = plt.subplots()
                pol_grid.plot(axis=ax, show=False)
                ax.set_aspect("equal")
                plt.show()
        self.pol_grids = pol_grids

    def write_grid(self, nslice=1, n_chunks=2):
        self.nslice = nslice
        self.n_chunks = n_chunks

        ycoords = np.linspace(0, 2.0 * np.pi / self.symmetry, self.ny, endpoint=False)
        self.grid = zb.grid.Grid(
            self.pol_grids, ycoords, 2.0 * np.pi / self.symmetry, yperiodic=True
        )
        self.maps = zb.make_maps(
            self.grid, self.magnetic_field, nslice=self.nslice, n_chunks=n_chunks
        )


# %% Poincare plot
Rmaj = 5.5
B0 = 2.5
m = 5
n = 5
iota_res = 1.0
r0 = 0.54
iota_b_input = 0.8
A = -8e-3
nx = 128 + 4
ny = 2
nz = 1024
flag_tor = True
flag_type_A_fun = 1
symmetry = 5
flag_form = 0
iota_res1 = 0.9
A1 = 0
style = "closed"
inner_radius = 0.4
outer_radius = 0.62

markarovgrid = Markarov_grid(
    Rmaj=Rmaj,
    B0=B0,
    m=m,
    n=n,
    iota_res=iota_res,
    r0=r0,
    iota_b_input=iota_b_input,
    A=A,
    nx=nx,
    ny=ny,
    nz=nz,
    flag_toroidal=flag_tor,
    flag_form=flag_form,
    A1=A1,
    iota_res1=iota_res1,
    symmetry=symmetry,
)
markarovgrid.calc_magnetic_field()


poin = markarovgrid.poincare(
    revs=1000,
    nums=10,
    maxx=outer_radius,
    minn=inner_radius,
    splits=1,
    symmetry=symmetry,
    nplot=ny,
    scatter=True,
    plotting=False,
)

markarovgrid.create_inner_line(Rmaj + inner_radius, plotting=False)

markarovgrid.create_outer_line(
    Rmaj + outer_radius,
    500,
    plotting=True,
    style=style,
    cutoff=0.99 if style == "open" else 0.0,
    bounds=nz // 256,
    bounds_find=1,
    closed_radius=Rmaj + 0.48,
)

markarovgrid.create_poloidal_grids(plotting=True)

# markarovgrid.write_grid()
