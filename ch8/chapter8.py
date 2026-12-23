"""All the code in Chapter 8, in order."""


# ===== 8.1 State-Space Models =====

import numpy as np

def cv_model(dt=1.0, q=0.05, r=1.0):
    """2D constant velocity model: state z = (p1, p2, v1, v2), observation y = (p1, p2)."""
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    Q1 = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])     # covariance from integrating the acceleration noise
    Q = np.zeros((4, 4)); Q[np.ix_([0, 2], [0, 2])] = Q1; Q[np.ix_([1, 3], [1, 3])] = Q1
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    R = r * np.eye(2)
    return F, Q, H, R


def simulate_lgssm(F, Q, H, R, z0, T, rng):
    """Draw a trajectory and observations from z_t = F z_{t-1} + q_t,  y_t = H z_t + r_t."""
    zs, ys = [], []
    z = z0
    for _ in range(T):
        z = F @ z + rng.multivariate_normal(np.zeros(len(z)), Q)
        zs.append(z); ys.append(H @ z + rng.multivariate_normal(np.zeros(H.shape[0]), R))
    return np.array(zs), np.array(ys)

F, Q, H, R = cv_model(dt=1.0, q=0.1, r=1.0)
rng = np.random.default_rng(22)
z0 = np.array([0., 0., 1., 0.])
zs, ys = simulate_lgssm(F, Q, H, R, z0, 30, rng)

print(np.sqrt(np.mean(np.sum((ys - zs[:, :2])**2, axis=1))))   # position error of the observations (RMSE)


# ===== 8.2 Filtering and Smoothing =====

from scipy.stats import norm

def predict_update_1d(m, v, Q, R, y):
    """Predict and update for a 1D random walk model."""
    m_pred, v_pred = m, v + Q            # predict: the variance grows by Q
    K = v_pred / (v_pred + R)            # how much to trust the observation over the prediction
    return m_pred, v_pred, m_pred + K * (y - m_pred), (1 - K) * v_pred, K

m_pred, v_pred, m_post, v_post, K = predict_update_1d(0.0, 1.0, 0.5, 0.8, 1.5)
print(v_pred, K, m_post, v_post)


# ===== 8.3 The Kalman Filter =====

def kf_predict(mu, Sigma, F, Q):
    """Predict step: mean and covariance of p(z_t | y_{1:t-1})."""
    return F @ mu, F @ Sigma @ F.T + Q


def kf_update(mu_pred, Sigma_pred, y, H, R):
    """Update step: pull the prediction toward the observation with the Kalman gain."""
    y_hat = H @ mu_pred
    S = H @ Sigma_pred @ H.T + R                     # innovation covariance
    K = Sigma_pred @ H.T @ np.linalg.inv(S)          # Kalman gain
    e = y - y_hat                                    # innovation
    mu = mu_pred + K @ e
    Sigma = (np.eye(len(mu)) - K @ H) @ Sigma_pred
    loglik = -0.5 * (e @ np.linalg.solve(S, e) + np.linalg.slogdet(2 * np.pi * S)[1])
    return mu, Sigma, loglik


def kalman_filter(ys, F, Q, H, R, mu0, Sigma0):
    """Run the Kalman filter over all the observations. Returns the filtering distributions and the log likelihood."""
    mu, Sigma = mu0, Sigma0
    out = {'mu_pred': [], 'Sigma_pred': [], 'mu': [], 'Sigma': []}
    ll = 0.0
    for y in ys:
        mu_p, Sig_p = kf_predict(mu, Sigma, F, Q)
        mu, Sigma, l = kf_update(mu_p, Sig_p, y, H, R)
        ll += l
        for k, v in zip(out, (mu_p, Sig_p, mu, Sigma)):
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    out['loglik'] = ll
    return out

mu0, Sigma0 = np.array([0., 0., 1., 0.]), np.eye(4)
kf = kalman_filter(ys, F, Q, H, R, mu0, Sigma0)

rmse = lambda est: np.sqrt(np.mean(np.sum((est[:, :2] - zs[:, :2])**2, axis=1)))
print(rmse(ys), rmse(kf['mu']), kf['loglik'])

for q in [0.001, 0.1, 10.0]:
    F_q, Q_q, _, _ = cv_model(q=q)
    kf_q = kalman_filter(ys, F_q, Q_q, H, R, mu0, Sigma0)
    print(q, rmse(kf_q['mu']), kf_q['loglik'])


# ===== 8.4 The Kalman Smoother =====

def rts_smoother(kf, F):
    """Rauch-Tung-Striebel smoother: correct the filter's results from the end backward."""
    mu_s, Sig_s = kf['mu'].copy(), kf['Sigma'].copy()
    for t in range(len(mu_s) - 2, -1, -1):
        J = kf['Sigma'][t] @ F.T @ np.linalg.inv(kf['Sigma_pred'][t + 1])     # smoother gain
        mu_s[t] = kf['mu'][t] + J @ (mu_s[t + 1] - kf['mu_pred'][t + 1])
        Sig_s[t] = kf['Sigma'][t] + J @ (Sig_s[t + 1] - kf['Sigma_pred'][t + 1]) @ J.T
    return mu_s, Sig_s

mu_s, Sigma_s = rts_smoother(kf, F)
print(rmse(kf['mu']), rmse(mu_s))
print(np.sqrt(kf['Sigma'][:, 0, 0]).mean(), np.sqrt(Sigma_s[:, 0, 0]).mean())   # average standard deviation of p1


# ===== 8.5.1 The Extended Kalman Filter =====

def ekf_step(mu, Sigma, y, f, jac_f, Q, h, jac_h, R):
    """One step of the extended Kalman filter: linearize f and h at the current mean."""
    Fz = jac_f(mu)
    mu_p = f(mu)
    Sig_p = Fz @ Sigma @ Fz.T + Q
    Hz = jac_h(mu_p)
    e = y - h(mu_p)
    S = Hz @ Sig_p @ Hz.T + R
    K = Sig_p @ Hz.T @ np.linalg.inv(S)
    return mu_p + K @ e, (np.eye(len(mu)) - K @ Hz) @ Sig_p

F, Q, _, _ = cv_model(dt=1.0, q=0.01)
R_radar = np.diag([0.5**2, np.deg2rad(2.0)**2])

def h_radar(z):
    return np.array([np.hypot(z[0], z[1]), np.arctan2(z[1], z[0])])

def jac_h_radar(z):
    r2 = z[0]**2 + z[1]**2; r = np.sqrt(r2)
    return np.array([[z[0] / r, z[1] / r, 0, 0], [-z[1] / r2, z[0] / r2, 0, 0]])

def simulate_radar(rng, T=60):
    z = np.array([-30., 20., 1.0, -0.3]); zs, ys = [], []
    for _ in range(T):
        z = F @ z + rng.multivariate_normal(np.zeros(4), Q)
        zs.append(z); ys.append(h_radar(z) + rng.multivariate_normal(np.zeros(2), R_radar))
    return np.array(zs), np.array(ys)

def run_filter(ys, step, mu0, S0, **kw):
    mu, S = mu0, S0; means, covs = [], []
    for y in ys:
        mu, S = step(mu, S, y, **kw); means.append(mu); covs.append(S)
    return np.array(means), np.array(covs)

S0 = np.diag([25., 25., 0.25, 0.25])
results = []
for seed in range(100):
    rng = np.random.default_rng(seed)
    zs_r, ys_r = simulate_radar(rng)
    mu0 = rng.multivariate_normal(np.array([-30., 20., 1.0, -0.3]), S0)
    M, C = run_filter(ys_r, ekf_step, mu0, S0, f=lambda z: F @ z, jac_f=lambda z: F,
                      Q=Q, h=h_radar, jac_h=jac_h_radar, R=R_radar)
    e = M - zs_r
    nees = np.mean([ei[:2] @ np.linalg.solve(Ci[:2, :2], ei[:2]) for ei, Ci in zip(e, C)])
    results.append((np.sqrt(np.mean(np.sum(e[:, :2]**2, 1))), nees))
results = np.array(results)
print(np.median(results, axis=0), (results[:, 1] > 10).sum())


# ===== 8.5.2 The Unscented Kalman Filter =====

def sigma_points(mu, Sigma, alpha=1.0, beta=2.0, kappa=None):
    """The 2n+1 sigma points, with weights for the mean and the covariance."""
    n = len(mu)
    kappa = 3.0 - n if kappa is None else kappa
    lam = alpha**2 * (n + kappa) - n
    L = np.linalg.cholesky((n + lam) * Sigma)
    pts = np.vstack([mu, mu + L.T, mu - L.T])        # spread out along the columns of L
    wm = np.full(2 * n + 1, 1 / (2 * (n + lam))); wc = wm.copy()
    wm[0] = lam / (n + lam); wc[0] = wm[0] + (1 - alpha**2 + beta)
    return pts, wm, wc


def unscented_transform(mu, Sigma, g, **kw):
    """Move the sigma points through g and match the mean and covariance of the output."""
    pts, wm, wc = sigma_points(mu, Sigma, **kw)
    Y = np.array([g(p) for p in pts])
    m = wm @ Y
    d = Y - m
    return m, (wc[:, None] * d).T @ d, pts, Y

m = np.array([1.0, np.pi / 2]); S = np.diag([0.02**2, 0.35**2])
polar_to_xy = lambda p: np.array([p[0] * np.cos(p[1]), p[0] * np.sin(p[1])])

rng = np.random.default_rng(0)
P = rng.multivariate_normal(m, S, 5000)
mc_mean = np.array([polar_to_xy(p) for p in P]).mean(axis=0)            # Monte Carlo (reference)
lin_mean = polar_to_xy(m)                                               # linearization (EKF)
ut_mean, ut_cov, _, _ = unscented_transform(m, S, polar_to_xy)          # unscented transform (UKF)
print(mc_mean[1], lin_mean[1], ut_mean[1])

def ukf_step(mu, Sigma, y, f, Q, h, R, **kw):
    """One step of the unscented Kalman filter: the unscented transform does both predict and update."""
    mu_p, Sig_p, _, _ = unscented_transform(mu, Sigma, f, **kw)
    Sig_p = Sig_p + Q
    pts, wm, wc = sigma_points(mu_p, Sig_p, **kw)
    Y = np.array([h(p) for p in pts])
    y_hat = wm @ Y
    dY, dZ = Y - y_hat, pts - mu_p
    S = (wc[:, None] * dY).T @ dY + R
    C = (wc[:, None] * dZ).T @ dY                    # cross-covariance of state and observation
    K = C @ np.linalg.inv(S)
    return mu_p + K @ (y - y_hat), Sig_p - K @ S @ K.T

results_ukf = []
for seed in range(100):
    rng = np.random.default_rng(seed)
    zs_r, ys_r = simulate_radar(rng)
    mu0 = rng.multivariate_normal(np.array([-30., 20., 1.0, -0.3]), S0)
    M, C = run_filter(ys_r, ukf_step, mu0, S0, f=lambda z: F @ z, Q=Q, h=h_radar, R=R_radar)
    e = M - zs_r
    nees = np.mean([ei[:2] @ np.linalg.solve(Ci[:2, :2], ei[:2]) for ei, Ci in zip(e, C)])
    results_ukf.append((np.sqrt(np.mean(np.sum(e[:, :2]**2, 1))), nees))
results_ukf = np.array(results_ukf)
print(np.median(results_ukf, axis=0), (results_ukf[:, 1] > 10).sum())


# ===== 8.6 Example: Orbit Determination =====

MU, RE, WE = 398600.4418, 6378.137, 7.2921159e-5     # km^3/s^2, km, rad/s
STATIONS = np.deg2rad([0.0, 120.0, 240.0])           # longitudes of the ground stations (2D, on the equator)

def accel(r):
    """Two-body motion: r'' = -mu r / |r|^3 (the last axis of r is (x, y))."""
    n = np.linalg.norm(r, axis=-1, keepdims=True)
    return -MU * r / n**3

def deriv(z):
    return np.concatenate([z[..., 2:], accel(z[..., :2])], axis=-1)

def rk4(z, dt):
    """Integrate the state (x, y, vx, vy) over dt seconds with fourth-order Runge-Kutta. Handles many states at once."""
    k1 = deriv(z); k2 = deriv(z + dt / 2 * k1); k3 = deriv(z + dt / 2 * k2); k4 = deriv(z + dt * k3)
    return z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def process_cov(dt, q):
    """Covariance from integrating continuous white acceleration noise (strength q) over dt."""
    Q = np.zeros((4, 4))
    for i in range(2):
        Q[np.ix_([i, i + 2], [i, i + 2])] = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    return Q

def station_state(t, lon):
    th = lon + WE * t
    return RE * np.array([np.cos(th), np.sin(th)]), RE * WE * np.array([-np.sin(th), np.cos(th)])

def visible(z, t, lon, min_elev_deg=10.0):
    rs, _ = station_state(t, lon)
    d = z[:2] - rs
    sin_el = d @ (rs / RE) / np.linalg.norm(d)
    return sin_el > np.sin(np.deg2rad(min_elev_deg))

def measure(z, t, lon):
    """Range and range rate seen from a ground station. z has shape (..., 4)."""
    rs, vs = station_state(t, lon)
    d, dv = z[..., :2] - rs, z[..., 2:] - vs
    rho = np.linalg.norm(d, axis=-1)
    return np.stack([rho, np.sum(d * dv, axis=-1) / rho], axis=-1)

def simulate_orbit(z0, dt, T, q, R, rng):
    """Simulate the true orbit and the list of observations from the stations that can see the satellite."""
    Q = process_cov(dt, q); z = z0.copy(); zs, obs = [], []
    for k in range(1, T + 1):
        z = rk4(z, dt) + rng.multivariate_normal(np.zeros(4), Q)
        t = k * dt
        ob = [(lon, measure(z, t, lon) + rng.multivariate_normal(np.zeros(2), R))
              for lon in STATIONS if visible(z, t, lon)]
        zs.append(z); obs.append(ob)
    return np.array(zs), obs

a, e = 7500.0, 0.05
rp = a * (1 - e); vp = np.sqrt(MU * (1 + e) / rp)
z0 = np.array([rp, 0.0, 0.0, vp])                    # start at perigee
period = 2 * np.pi * np.sqrt(a**3 / MU)
dt, q = 20.0, 1e-12
T = int(2 * period / dt)
R_os = np.diag([0.1**2, 0.001**2])                   # 100 m, 1 m/s

rng = np.random.default_rng(0)
zs_o, obs = simulate_orbit(z0, dt, T, q, R_os, rng)
print(period / 60, T, sum(1 for o in obs if o))

def jac_accel(r):
    """Derivative of the acceleration with respect to position (gravity gradient matrix)."""
    n = np.linalg.norm(r)
    return MU * (3 * np.outer(r, r) / n**5 - np.eye(2) / n**3)

def propagate_stm(z, dt, n_sub=4):
    """Integrate the state together with the state transition matrix Phi = dz(t+dt)/dz(t), the Jacobian for the EKF."""
    Phi = np.eye(4); h = dt / n_sub
    def d(z, P):
        A = np.zeros((4, 4)); A[:2, 2:] = np.eye(2); A[2:, :2] = jac_accel(z[:2])
        return deriv(z), A @ P
    for _ in range(n_sub):
        k1 = d(z, Phi); k2 = d(z + h/2*k1[0], Phi + h/2*k1[1])
        k3 = d(z + h/2*k2[0], Phi + h/2*k2[1]); k4 = d(z + h*k3[0], Phi + h*k3[1])
        z = z + h/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]); Phi = Phi + h/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
    return z, Phi

def jac_measure(z, t, lon):
    rs, vs = station_state(t, lon)
    d, dv = z[:2] - rs, z[2:] - vs
    rho = np.linalg.norm(d); rdot = d @ dv / rho
    Hm = np.zeros((2, 4))
    Hm[0, :2] = d / rho
    Hm[1, :2] = dv / rho - rdot * d / rho**2; Hm[1, 2:] = d / rho
    return Hm

def ekf_orbit(obs, mu0, S0, dt, q, R):
    Q = process_cov(dt, q); mu, S = mu0.copy(), S0.copy(); M, C = [], []
    for k, ob in enumerate(obs, start=1):
        mu, Phi = propagate_stm(mu, dt)
        S = Phi @ S @ Phi.T + Q
        for lon, y in ob:                                # update with each visible station in turn
            Hm = jac_measure(mu, k * dt, lon)
            Sy = Hm @ S @ Hm.T + R
            Kg = S @ Hm.T @ np.linalg.inv(Sy)
            mu = mu + Kg @ (y - measure(mu, k * dt, lon)); S = (np.eye(4) - Kg @ Hm) @ S
        M.append(mu); C.append(S)
    return np.array(M), np.array(C)

def ukf_orbit(obs, mu0, S0, dt, q, R, alpha=1.0):
    Q = process_cov(dt, q); mu, S = mu0.copy(), S0.copy(); M, C = [], []
    for k, ob in enumerate(obs, start=1):
        pts, wm, wc = sigma_points(mu, S, alpha=alpha)
        P = rk4(pts, dt); mu = wm @ P; d = P - mu; S = (wc[:, None] * d).T @ d + Q
        for lon, y in ob:
            pts, wm, wc = sigma_points(mu, S, alpha=alpha)
            Y = measure(pts, k * dt, lon); yh = wm @ Y
            dY, dZ = Y - yh, pts - mu
            Sy = (wc[:, None] * dY).T @ dY + R; Cz = (wc[:, None] * dZ).T @ dY
            Kg = Cz @ np.linalg.inv(Sy)
            mu = mu + Kg @ (y - yh); S = S - Kg @ Sy @ Kg.T
        M.append(mu); C.append(S)
    return np.array(M), np.array(C)

def pf_orbit(obs, mu0, S0, dt, q, R, N, rng):
    """Bootstrap particle filter (Section 3.3.1): move with the dynamics, weight by the likelihood, resample."""
    Q = process_cov(dt, q); Rinv = np.linalg.inv(R)
    X = rng.multivariate_normal(mu0, S0, size=N); M, C, ESS = [], [], []
    for k, ob in enumerate(obs, start=1):
        X = rk4(X, dt) + rng.multivariate_normal(np.zeros(4), Q, size=N)
        logw = np.zeros(N)
        for lon, y in ob:
            e = y - measure(X, k * dt, lon)
            logw += -0.5 * np.einsum('ni,ij,nj->n', e, Rinv, e)
        w = np.exp(logw - logw.max()); w /= w.sum()
        ESS.append(1 / np.sum(w**2))
        m = w @ X; d = X - m; M.append(m); C.append((w[:, None] * d).T @ d)
        if ob:                                           # systematic resampling
            u = (rng.random() + np.arange(N)) / N
            X = X[np.minimum(np.searchsorted(np.cumsum(w), u), N - 1)]
    return np.array(M), np.array(C), np.array(ESS)

S0 = np.diag([5.0**2, 5.0**2, 0.005**2, 0.005**2])
mu0 = rng.multivariate_normal(z0, S0)

M_ekf, C_ekf = ekf_orbit(obs, mu0, S0, dt, q, R_os)
M_ukf, C_ukf = ukf_orbit(obs, mu0, S0, dt, q, R_os)
M_pf, C_pf, ess = pf_orbit(obs, mu0, S0, dt, q, R_os, 5000, np.random.default_rng(1))

for name, M in [('EKF', M_ekf), ('UKF', M_ukf), ('PF', M_pf)]:
    pos_err = np.linalg.norm(M[:, :2] - zs_o[:, :2], axis=1)
    print(name, np.sqrt(np.mean(pos_err[T // 2:]**2)))     # position RMSE over the second orbit (km)
print(ess[0])
