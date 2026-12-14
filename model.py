"""Spatial plaque model — step 1: susceptible, infected, free phage."""

import numpy as np
from scipy.integrate import solve_ivp


# ----------------------------------------------------------------------
# defaults (dimensionless)
# ----------------------------------------------------------------------
K_ADS  = 1.0        # adsorption rate
B_INIT = 1.0        # initial susceptible density
R_MAT  = 1.0 / 1.5  # maturation rate: mean latency 1.5 with one compartment
D_P    = 1.0        # phage diffusion
BETA   = 50.0       # burst size
L      = 60.0       # domain length
T      = 16.0       # total time


def laplacian(u, dx):
    """Second derivative with no-flux (mirrored) ends."""
    lap = (np.roll(u, 1) - 2.0 * u + np.roll(u, -1)) / dx**2
    lap[0]  = (u[1]  - u[0])  / dx**2
    lap[-1] = (u[-2] - u[-1]) / dx**2
    return lap


def front_position(B_profile, x, level=0.5):
    """Largest x where B is still below `level`; nan if there is none."""
    idx = np.where(B_profile < level)[0]
    if idx.size == 0:
        return np.nan
    return x[idx[-1]]


def run(N, k=K_ADS, B_init=B_INIT, r=R_MAT, D=D_P, beta=BETA, L=L, T=T,
        n_times=101, rtol=1e-8, atol=1e-10):
    """Integrate the model on an N-point grid. Returns (speed, sol, x)."""
    dx = L / N
    x = np.linspace(0.0, L - dx, N)
    t_eval = np.linspace(0.0, T, n_times)

    B0 = np.full(N, B_init)
    I0 = np.zeros(N)
    P0 = np.zeros(N)
    P0[x < 0.5] = 0.1
    y0 = np.concatenate([B0, I0, P0])

    def rhs(t, y):
        B = y[0:N]
        I = y[N:2*N]
        P = y[2*N:3*N]
        infect = k * P * B
        dB = -infect
        dI = infect - r * I
        dP = beta * r * I - infect + D * laplacian(P, dx)
        return np.concatenate([dB, dI, dP])

    sol = solve_ivp(rhs, (0.0, T), y0, method="LSODA",
                    t_eval=t_eval, rtol=rtol, atol=atol)

    B = sol.y[0:N, :]
    pos = np.array([front_position(B[:, ti], x) for ti in range(sol.t.size)])

    late = (sol.t > 0.5 * sol.t[-1]) & np.isfinite(pos)
    speed, _ = np.polyfit(sol.t[late], pos[late], 1)

    return speed, sol, x