"""Spatial plaque model with arbitrium signalling and cellular uptake.

As model_arbitrium, with an extra sink: cells take arbitrium up at rate
u_take * A * (B + I + L), representing import through the oligopeptide
permease.  The sink therefore follows where live cells are.
"""
import numpy as np
from scipy.integrate import solve_ivp
import scipy.sparse as sp


G_MAX   = 2.0        # /h
N0      = 30.0       # /μm²
K_MONOD = N0 / 5
BETA    = 100.0
D_P     = 4e4        # μm²/h
D_N     = 4e5        # μm²/h
B_INIT  = 1/320      # /μm²  (his figure caption)
ALPHA   = 0.005
TAU     = 1.5        # latency in units of 1/g(n), not hours
L       = 6000.0     # μm
T       = 10.0       # h
K_ADS   = 160        # comes from eta = 8 * 10^4  and a 0.5mm
DELTA   = 0.003
D_A     = 10 * D_P
SIGMA   = 1.0
DELTA_A = 2
K       = 0.06
HILL    = 2
ALPHA_MAX = 0.005
U_TAKE = 0.03        # μm²/h — per-cell uptake of arbitrium
 
 
def laplacian_radial(u, dx, r):
    """(1/r) d/dr (r du/dr), conservative form, no-flux at both ends."""
    n = len(u)
    rf = np.arange(n + 1) * dx          # cell faces: 0, dx, 2dx, ...
    flux = np.zeros(n + 1)
    flux[1:-1] = rf[1:-1] * (u[1:] - u[:-1]) / dx
    return (flux[1:] - flux[:-1]) / (r * dx)
 
def laplacian_cartesian(u, dx, r=None):
    lap = (np.roll(u, 1) - 2.0 * u + np.roll(u, -1)) / dx**2
    lap[0]  = (u[1]  - u[0])  / dx**2
    lap[-1] = (u[-2] - u[-1]) / dx**2
    return lap
 
def front_position(B_profile, x, level=0.5 * B_INIT):
    """Largest x where B is still below `level`; nan if there is none."""
    idx = np.where(B_profile < level)[0]
    if idx.size == 0:
        return np.nan
    return x[idx[-1]]
 
 
def run(N, n_stages=10, k=K_ADS, B_init=B_INIT, alpha=ALPHA, nutrient=True,
        g_max=G_MAX, K_monod=K_MONOD, n0=N0, D_n=D_N, tau=TAU, D_p=D_P, beta=BETA,
        L_dom=L, T=T, n_times=101, rtol=1e-8, atol=1e-10, growth=True, delta=DELTA, 
        radial=True, rule='signal', sigma=SIGMA, K=K, delta_A=DELTA_A, hill=HILL, alpha_max=ALPHA_MAX,
        d_A=D_A, u_take=U_TAKE):
    """Integrate the model on an N-point radial grid.

    Returns (radius, sol, r):
      radius  final plaque radius: the outermost ring where B has fallen below
              half its initial value at the last output time.  nan if the front
              never forms.  (A straight-line speed is not reported: the front
              decelerates to a stop as the lawn exhausts the nutrient, so any
              fitted slope depends on the window chosen.)
      sol     the solve_ivp result; sol.y has shape ((n_stages + 6) * N, n_times).
      r       ring centres, (arange(N) + 0.5) * dx.

    State layout, blocks of N, in this order:
        [ B | I_0 ... I_{n-1} | L | P | nut | A | dec ],  (n_stages + 6) * N total

    With n = n_stages, block j spans sol.y[j*N : (j+1)*N, :]:
        B    0            uninfected bacteria
        I_i  1 .. n       infected, maturation stage i (I_{n-1} is about to lyse)
        L    n+1          lysogens — these keep growing, unlike dec
        P    n+2          free phage
        nut  n+3          nutrient
        A    n+4          arbitrium signal
        dec  n+5  (-N:)   cumulative lysogeny decisions; a pure accumulator,
                          never read by the dynamics

    `rule` selects the lysogeny term: 'constant' (alpha per infection),
    'moi' (co-infection, rate alpha*k*P on stage-0 cells), or 'signal'
    (Hill response to A, ceiling alpha_max, half-max at K).
    """
    dx = L_dom / N
    r = (np.arange(N) + 0.5) * dx        # cell centres, either geometry
    lap = ((lambda u: laplacian_radial(u, dx, r)) if radial
           else (lambda u: laplacian_cartesian(u, dx)))
    t_eval = np.linspace(0.0, T, n_times)
 
    # n sequential compartments at rate r give mean latency n/r = tau
 
    B0   = np.full(N, B_init)
    I0 = np.zeros(n_stages * N)
    I0[0] = 1.0 / (np.pi * dx**2)        # one infected bacterium in the first cell
    P0 = np.zeros(N)
    Lys0 = np.zeros(N)
    A0 = np.zeros(N)
    # P0[x < 20.0] = 0.1
    nut0 = np.full(N, n0)
    dec0 = np.zeros(N)
    y0 = np.concatenate([B0, I0, Lys0, P0, nut0, A0, dec0])
 
    def rhs(t, y):
        n   = n_stages
        B   = y[0:N]
        I   = y[N:(n+1)*N].reshape(n, N)
        Lys = y[(n+1)*N:(n+2)*N]
        P   = y[(n+2)*N:(n+3)*N]
        nut = y[(n+3)*N:(n+4)*N]
        A   = y[(n+4)*N:(n+5)*N]
        # dec is a pure accumulator — its value is never read

        g = g_max * nut / (nut + K_monod) if nutrient else np.ones(N)
        r_mat = (n / tau) * g

        infect  = k * P * B
        if rule == "constant":
            to_lyso = alpha * infect
        elif rule == "moi":
            to_lyso = alpha * k * P * I[0]
        elif rule == 'signal':
            to_lyso = alpha_max * A**hill / (K**hill + A**hill) * infect

        # dB = g * B - infect

        dI = np.empty_like(I)
        dI[0] = infect - to_lyso - r_mat * I[0]
        #growth flag
        grow = 1.0 if growth else 0.0
        dB   = grow * g * B - infect
        dLys = to_lyso + grow * g * Lys
        dnut = -grow * g * (B + Lys) + D_n * lap(nut)
        cells = B + I.sum(axis=0) + Lys
        dA = (sigma * r_mat * I[-1]
              - delta_A * A
              - u_take * A * cells
              + d_A * lap(A))
        for i in range(1, n):
            dI[i] = r_mat * (I[i-1] - I[i])

        # dLys = to_lyso + g * Lys
        dP   = (beta * r_mat * I[-1]
                - k * P * (B + I.sum(axis=0) + Lys)
                + D_p * lap(P) - delta * P)
        # dnut = -g * (B + Lys) + D_n * laplacian(nut, dx)
        ddec = to_lyso

        return np.concatenate([dB, dI.ravel(), dLys, dP, dnut, dA, ddec])
    nb  = n_stages + 6
    tri = sp.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(N, N))
    jac_sparsity = sp.kron(np.ones((nb, nb)), tri, format="csr")
 
    sol = solve_ivp(rhs, (0.0, T), y0, method="BDF", t_eval=t_eval,
                    rtol=rtol, atol=atol, jac_sparsity=jac_sparsity)
 
    B = sol.y[0:N, :]
    pos = np.array([front_position(B[:, ti], r, 0.5 * B_init)
                    for ti in range(sol.t.size)])
    finite = pos[np.isfinite(pos)]
    radius = finite[-1] if finite.size else np.nan

    return radius, sol, r
 
 
if __name__ == "__main__":
    R_cart, _, _ = run(600, radial=False)
    R_rad,  _, _ = run(600, radial=True)
    print(f"cartesian R = {R_cart:.0f} um   radial R = {R_rad:.0f} um")
 