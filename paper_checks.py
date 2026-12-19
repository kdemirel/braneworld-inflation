#!/usr/bin/env python3
"""Symbolic and numerical verification of the equations in
"Braneworld inflation along a holographic renormalization group flow".

Sections 1-13 keep kappa explicit and use a canonically normalised scalar:
  S = Int d^5x sqrt(-g) [ R/(2 kappa^2) - (1/2)(d phi)^2 - V ] - Int d^4x sqrt(-h) lambda(phi),
  V = W'^2/8 - kappa^2 W^2/6,   ds^2 = dr^2 + e^{2A(r)} eta,   A' = -kappa^2 W/6,   phi' = W'/2,
  signature (-,+,+,+,+), kappa^2 = 8 pi G_5.
The paper absorbs kappa:  phi_paper = kappa phi,  W_paper = kappa^2 W,  sigma = kappa^2 lambda.
Every identity below holds for arbitrary kappa; put kappa = 1 to read it in the paper's variables.
Sections 14 and 15 work directly in the paper's variables; section 15 covers the revised Sec. 4.3 and App. C.  Equation numbers refer to the paper.
Run:  python3 paper_checks.py      (needs sympy, numpy, scipy; about two minutes)
"""
import sys
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

FAILED = []


def check(label, expr=None, ok=None):
    """expr must simplify to zero, or ok must be True."""
    if ok is None:
        e = sp.simplify(expr)
        ok = (e == 0)
    print(f"[{'ok' if ok else 'FAIL'}] {label}")
    if not ok:
        FAILED.append(label)
        if expr is not None:
            print('      residual:', sp.simplify(expr))


def numcheck(label, a, b, tol=1e-8):
    ok = abs(a - b) <= tol*max(1.0, abs(a), abs(b))
    print(f"[{'ok' if ok else 'FAIL'}] {label}:  {a:.10g}  vs  {b:.10g}")
    if not ok:
        FAILED.append(label)


kap = sp.symbols('kappa', positive=True)
r, t, x1, x2, x3 = sp.symbols('r t x1 x2 x3', real=True)
p = sp.Symbol('p', real=True)
Wf = sp.Function('W')

# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def geometry(g, coords):
    n = len(coords)
    ginv = g.inv()
    Gam = [[[sp.simplify(sum(ginv[a, d]*(sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b])
                                      - sp.diff(g[b, c], coords[d])) for d in range(n))/2)
             for c in range(n)] for b in range(n)] for a in range(n)]
    def ric(b, c):
        out = 0
        for a in range(n):
            out += sp.diff(Gam[a][b][c], coords[a]) - sp.diff(Gam[a][b][a], coords[c])
            for d in range(n):
                out += Gam[a][a][d]*Gam[d][b][c] - Gam[a][c][d]*Gam[d][b][a]
        return sp.simplify(out)
    Ric = sp.Matrix(n, n, ric)
    Rs = sp.simplify(sum(ginv[a, b]*Ric[a, b] for a in range(n) for b in range(n)))
    return ginv, Gam, Ric, Rs


print('== 1. Bulk: the first-order flow solves the field equations (Eqs. 2.2-2.3) ==')
A = sp.Function('A')(r)
phi = sp.Function('phi')(r)
coords = [t, x1, x2, x3, r]
g5 = sp.diag(-sp.exp(2*A), sp.exp(2*A), sp.exp(2*A), sp.exp(2*A), 1)
ginv, Gam, Ric, Rs = geometry(g5, coords)
G = sp.simplify(Ric - g5*Rs/2)
W = Wf(phi)
dW = lambda k: sp.diff(Wf(p), p, k).subs(p, phi)
V = dW(1)**2/8 - kap**2*W**2/6
Vp = sp.diff(Wf(p)**0*(sp.diff(Wf(p), p)**2/8 - kap**2*Wf(p)**2/6), p).subs(p, phi)
T5 = sp.zeros(5, 5)
for a_ in range(5):
    for b_ in range(5):
        T5[a_, b_] = sp.diff(phi, coords[a_])*sp.diff(phi, coords[b_]) - g5[a_, b_]*(sp.diff(phi, r)**2/2 + V)

def on_flow(e):
    e = e.subs(sp.diff(A, r, 2), sp.diff(-kap**2*W/6, r)).subs(sp.diff(A, r), -kap**2*W/6).doit()
    e = e.subs(sp.diff(phi, r, 2), sp.diff(dW(1)/2, r)).doit()
    e = e.subs(sp.diff(phi, r), dW(1)/2).doit()
    return sp.simplify(e)

check('Einstein equation (rr)', on_flow(G[4, 4] - kap**2*T5[4, 4]))
check('Einstein equation (tt)', on_flow(G[0, 0] - kap**2*T5[0, 0]))
check('Einstein equation (xx)', on_flow(G[1, 1] - kap**2*T5[1, 1]))
check('scalar equation', on_flow(sp.diff(phi, r, 2) + 4*sp.diff(A, r)*sp.diff(phi, r) - Vp))

print('== 2. Moving brane: extrinsic curvature and junction conditions (Eqs. 2.6-2.9, A.1) ==')
# Brane world-line (t(tau), r(tau)) in ds^2 = dr^2 + e^{2A}(-dt^2 + dx^2), with e^{2A} tdot^2 - rdot^2 = 1.
Ap, Aval, rd, rdd = sp.symbols('A_p A_b rdot rddot', real=True)       # A'(r_b), A(r_b), dr/dtau, d^2r/dtau^2
Gam_b = [[[Gam[a][b][c].subs(sp.Derivative(A, r), Ap).subs(A, Aval) for c in range(5)]
          for b in range(5)] for a in range(5)]
td = sp.sqrt(1 + rd**2)*sp.exp(-Aval)                                  # dt/dtau
tdd = sp.exp(-Aval)*(rd*rdd/sp.sqrt(1 + rd**2) - sp.sqrt(1 + rd**2)*Ap*rd)   # d^2t/dtau^2
e_tau, de_tau = [td, 0, 0, 0, rd], [tdd, 0, 0, 0, rdd]
e_x = [0, 1, 0, 0, 0]
n_low = [-sp.exp(Aval)*rd, 0, 0, 0, sp.exp(Aval)*td]                   # unit normal pointing to larger r
check('normal is unit and orthogonal to the world-line',
      sp.Matrix([-sp.exp(-2*Aval)*n_low[0]**2 + n_low[4]**2 - 1, n_low[0]*td + n_low[4]*rd]).norm())
def K_of(ea, eb, dea_b):                                               # K_ab = -n_A (d_a e_b^A + Gamma^A_BC e_a^B e_b^C)
    out = 0
    for a_ in range(5):
        acc = dea_b[a_]
        for b_ in range(5):
            for c_ in range(5):
                acc += Gam_b[a_][b_][c_]*ea[b_]*eb[c_]
        out += -n_low[a_]*acc
    return sp.simplify(out)
Ktt = K_of(e_tau, e_tau, de_tau)
Kxx = K_of(e_x, e_x, [0]*5)
hxx = sp.exp(2*Aval)
check("K_ij = A' sqrt(1+rdot^2) h_ij", Kxx/hxx - Ap*sp.sqrt(1 + rd**2))
check("K_tautau = -[rddot + A'(1+rdot^2)]/sqrt(1+rdot^2)", Ktt + (rdd + Ap*(1 + rd**2))/sp.sqrt(1 + rd**2))
Tsym = sp.symbols('T', positive=True)
s = sp.sqrt(Tsym**2 - 1)
Wb, Wbp = sp.symbols('W_b Wp_b', real=True)
ApB = -kap**2*Wb/6
check('junction (ij):   K_ij = -(kappa^2/6) T W h_ij  for rdot=-s',
      (Kxx/hxx).subs({Ap: ApB, rd: -s}) + kap**2*Tsym*Wb/6)
check('junction (tautau): K_tautau = +(kappa^2/6) T W   (h_tautau=-1)',
      Ktt.subs({Ap: ApB, rd: -s, rdd: 0}) - kap**2*Tsym*Wb/6)
check("junction (scalar): n.dphi = sqrt(1+rdot^2) phi' = T W'/2", sp.sqrt(1 + s**2)*Wbp/2 - Tsym*Wbp/2)

print('== 3. Hamilton-Jacobi form on the brane (Eqs. 2.10-2.12) ==')
ph = sp.Symbol('varphi', real=True)           # phi (dimensionful)
Wg = sp.Function('W')(ph)
H = kap**2*s*Wg/6
phidot = -s*sp.diff(Wg, ph)/2
check('phidot = -(3/kappa^2) dH/dphi', phidot + 3*sp.diff(H, ph)/kap**2)
check('Hdot = -(kappa^2/3) phidot^2', sp.diff(H, ph)*phidot + kap**2*phidot**2/3)
beta = -3*sp.diff(Wg, ph)/(kap*Wg)            # d(kappa phi)/dA along the flow
check('beta = kappa phi_r / A_r', beta - kap*(sp.diff(Wg, ph)/2)/(-kap**2*Wg/6))
check('eps_H = beta^2/3', -sp.diff(H, ph)*phidot/H**2 - beta**2/3)
check('d(kappa phi)/dN = beta (brane frame, exact)', kap*phidot/H - beta)

print('== 4. Fixed point: operator dimension (Eq. 2.5) ==')
W0, W2, dl = sp.symbols('W_0 W_2 delta', real=True)
Wfp = W0 + W2*ph**2/2                       # W near a fixed point at phi = 0
Vfp = sp.diff(Wfp, ph)**2/8 - kap**2*Wfp**2/6
m2 = sp.diff(Vfp, ph, 2).subs(ph, 0)
ell_fp = 6/(kap**2*W0)
check('m^2 ell^2 = delta (delta+4),  delta = -3 W"/(kappa^2 W)',
      (m2*ell_fp**2).subs(W2, -dl*kap**2*W0/3) - dl*(dl + 4))
check("beta' = delta at the fixed point", sp.diff((-3*sp.diff(Wfp, ph)/(kap*Wfp)), ph).subs(ph, 0)/kap
      - (-3*W2/(kap**2*W0)))

print('== 5. Reduction of the five-dimensional curvature (Eqs. B.2-B.3) ==')
H0 = sp.symbols('H_0', positive=True)
g5c = sp.diag(-sp.exp(2*A), *([sp.exp(2*A)*sp.exp(2*H0*t)]*3), 1)     # g = de Sitter with Hubble rate H0
_, _, _, R5c = geometry(g5c, coords)
check("R_5 = e^{-2A} R[g] - 8A'' - 20 A'^2", R5c - (sp.exp(-2*A)*12*H0**2 - 8*sp.diff(A, r, 2) - 20*sp.diff(A, r)**2))

check('Eq. (B.3): the bulk Lagrangian without R[g] is a total derivative on the flow',
      on_flow(sp.exp(4*A)*((-4*sp.diff(A, r, 2) - 10*sp.diff(A, r)**2)/kap**2 - sp.diff(phi, r)**2/2 - V)
              - sp.diff(sp.exp(4*A)*W, r)/6))

print('== 6. Low-energy action (3.1) on the exact solution ==')
eta = sp.Symbol('eta', real=True)
tt = sp.Function('t')(eta)                   # brane position r = t(eta) in the frame g (flat on the solution)
aF, WF_, fF = sp.Function('a'), sp.Function('W'), sp.Function('f')
u = s/Tsym                                   # coordinate velocity
tp = -u*aF(tt)
def d_eta(e):
    e = sp.diff(e, eta).subs(sp.Derivative(tt, eta), tp)
    e = e.subs(sp.Derivative(aF(tt), tt), -kap**2*WF_(tt)*aF(tt)/6)
    e = e.subs(sp.Derivative(fF(tt), tt), -aF(tt)**2/kap**2)
    return sp.simplify(e)
fpp = d_eta(d_eta(fF(tt)))
kkin = -aF(tt)**2*WF_(tt)                    # action: f R - (1/2) k (dt)^2 - V4
V4 = aF(tt)**4*(Tsym - 1)*WF_(tt)
check('(ij) equation  f\'\' + k t\'^2/2 = 0  holds exactly', fpp + kkin*tp**2/2)
res00 = sp.simplify((kkin*tp**2/2 + V4)/(aF(tt)**4*WF_(tt)))
xs = sp.Symbol('x', positive=True)
ser = sp.series(res00.subs(Tsym, 1 + xs), xs, 0, 3).removeO()
check('(00) constraint holds up to O((T-1)^2)', ok=(sp.simplify(ser - sp.Rational(3, 2)*xs**2) == 0))

print('== 7. Planck-mass function and Einstein frame (Eqs. 3.2-3.6, B.7-B.8) ==')
Fg = sp.Function('F')(ph)
F0 = sp.Symbol('F_0', positive=True)
Fphi = (2*kap**2*Wg*Fg/3 - 4)/sp.diff(Wg, ph)          # from dF/dr_b = -2 - 2A'F and phi' = W'/2
ellg = 6/(kap**2*Wg)
check('dF/dA = -2 (F - ell)', Fphi*beta/kap + 2*(Fg - ellg))
Fdot = Fphi*phidot
Ht = sp.sqrt(F0/Fg)*(H + Fdot/(2*Fg))
check('H_E = sqrt(T^2-1) sqrt(F0) F^{-3/2}', sp.simplify(Ht**2 - s**2*F0/Fg**3))
HtE = s*sp.sqrt(F0)*Fg**sp.Rational(-3, 2)
dHt = sp.diff(HtE, ph).subs(sp.diff(Fg, ph), Fphi)*phidot*sp.sqrt(F0/Fg)
Fs = sp.Symbol('F_s', positive=True)
epsE = sp.simplify((-dHt/HtE**2).subs(Fg, Fs))
check('eps_E = 3 (1 - F/ell)', epsE - 3*(1 - Fs/ellg))
check('d(kappa phi)/dN_E = beta F/ell', sp.simplify((kap*phidot*sp.sqrt(F0/Fg)/HtE).subs(Fg, Fs) - beta*Fs/ellg))
# Einstein-frame kinetic function and potential from  f R - (1/2) k (dt)^2 - V4,  f = e^{2A} F/(2 kappa^2)
M, aa = sp.symbols('M a_b', positive=True)
lam = sp.Function('lambda')(ph)
fval = aa**2*Fg/(2*kap**2)
K_t = M**2*((-aa**2*Wg)/(2*fval) + sp.Rational(3, 2)*((-aa**2/kap**2)/fval)**2)
K_phi = sp.simplify(4*K_t/sp.diff(Wg, ph)**2)                   # d phi = (W'/2) dt
check('M^2 Z = 4 M^2 (6 - kappa^2 W F)/(F^2 W\'^2)  (Eq. 3.4; phi canonical here)', K_phi - 4*M**2*(6 - kap**2*Wg*Fg)/(Fg**2*sp.diff(Wg, ph)**2))
V_E = sp.simplify(M**4*aa**4*(lam - Wg)/(4*fval**2))
check('V_E = kappa^4 M^4 (lambda - W)/F^2', V_E - kap**4*M**4*(lam - Wg)/Fg**2)
eb = sp.Symbol('e')
F_lead = ellg*(1 - beta**2/6)
hp_ = sp.Symbol('phihat_', real=True)                 # dF/dA + 2(F - ell) for F = ell(1 - beta^2/6), beta = e b(phihat)
bfn = sp.Function('b')(hp_)
ell_h = sp.Function('ell')(hp_)
betah = eb*bfn
dA = lambda e_: betah*sp.diff(e_, hp_)                 # d/dA = beta d/dphihat along the flow
resF = (dA(ell_h*(1 - betah**2/6)) + 2*(ell_h*(1 - betah**2/6) - ell_h)).subs(sp.Derivative(ell_h, hp_), betah*ell_h/3)
check('F = ell (1 - beta^2/6) solves the F equation up to O(beta^4, beta^2 beta\')',
      ok=(sp.expand(resF).coeff(eb, 2) == 0 and sp.expand(resF).coeff(eb, 1) == 0 and sp.expand(resF).coeff(eb, 0) == 0))
K_lead = sp.simplify(K_phi.subs(Fg, F_lead))
check('M^2 Z -> kappa^2 M^2 at leading order, i.e. Z -> 1 for phi_paper = kappa phi', sp.limit(K_lead.subs(sp.diff(Wg, ph), eb*Wg), eb, 0) - kap**2*M**2)

print('== 8. Slow-roll observables, V ~ W^n (Eqs. 4.1-4.5) ==')
hph, nn = sp.symbols('phihat n', positive=True)        # hat phi = kappa phi; chi = M hat phi
Wh = sp.Function('W')(hph)
bet = -3*sp.diff(Wh, hph)/Wh
Vn = Wh**nn
epsV = (sp.diff(Vn, hph)/Vn)**2/2
etaV = sp.diff(Vn, hph, 2)/Vn
check('r = 16 eps_V = (8 n^2/9) beta^2', 16*epsV - 8*nn**2*bet**2/9)
check("n_s - 1 = -(2n/3) beta' - (n^2/9) beta^2", (-6*epsV + 2*etaV) - (-2*nn*sp.diff(bet, hph)/3 - nn**2*bet**2/9))
check('d phihat/dN = n beta/3', -sp.diff(Vn, hph)/Vn - nn*bet/3)
Nn, gam, b0, N0 = sp.symbols('N gamma beta_0 N_0', positive=True)
bfun = sp.Function('beta')(hph)
ns_b = -2*nn*sp.diff(bfun, hph)/3 - nn**2*bfun**2/9
r_b = 8*nn**2*bfun**2/9
alpha_b = (nn*bfun/3)*sp.diff(ns_b, hph)
# exponential class: beta = -beta0 exp(-gamma phihat);  N + N0 = 3 exp(gamma phihat)/(n gamma beta0)
bII = -b0*sp.exp(-gam*hph)
phN = sp.log(nn*gam*b0*(Nn + N0)/3)/gam
sub = lambda e: sp.simplify(e.subs(bfun, bII).doit().subs(hph, phN))
check('exponential class: n_s - 1 = -2/N - 1/(gamma^2 N^2)', sub(ns_b) + 2/(Nn + N0) + 1/(gam**2*(Nn + N0)**2))
check('exponential class: r = 8/(gamma^2 N^2)', sub(r_b) - 8/(gam**2*(Nn + N0)**2))
check('exponential class: running = -2/N^2 + O(N^-3)',
      sp.limit(sub(alpha_b)*(Nn + N0)**2, Nn, sp.oo) + 2)
bq = sp.symbols('b_q', positive=True)
for qv in (2, 3, 5):
    bmono = bq*hph**qv
    phm = (3/(nn*bq*(qv - 1)*Nn))**sp.Rational(1, qv - 1)       # N = 3 phihat^{1-q}/(n b (q-1))
    check(f'monomial class q={qv}: n_s - 1 -> -2q/((q-1)N)',
          sp.simplify((-2*nn*sp.diff(bmono, hph)/3).subs(hph, phm) + sp.Rational(2*qv, qv - 1)/Nn))
check('linear class: n_s - 1 -> -(2n/3) delta', sp.simplify(-2*nn*sp.diff(dl*hph, hph)/3 + 2*nn*dl/3))

print('== 9. Tensor amplitude at a fixed point for g = 1 (Eq. 4.8; Eq. 4.2 for T -> 1) ==')
G5, ell = sp.symbols('G_5 ell', positive=True)
a_c = sp.pi*ell**3/(8*G5)
Pt_low = 2*(s**2/ell**2)*(8*sp.pi*G5)/(sp.pi**2*ell)          # 2 H^2/(pi^2 M_P^2), M_P^2 = ell/kappa^2
check('2 H^2 kappa^2/(pi^2 ell) = 2 (T^2-1)/c  with c = pi ell^3/(8 G_5)', Pt_low - 2*(Tsym**2 - 1)/a_c)

print('== 10. Bound states on the de Sitter brane (Eqs. 4.7-4.11, C.3-C.7) ==')
y, y0 = sp.symbols('y y_0', positive=True)
gy = 2*sp.integrate(sp.sinh(y)**2, (y, 0, y0))/sp.sinh(y0)**2
check('M_eff^2 kappa^2/ell = coth y0 - y0/sinh^2 y0', (gy - (sp.coth(y0) - y0/sp.sinh(y0)**2)).rewrite(sp.exp))
gT = Tsym - (Tsym**2 - 1)*sp.acoth(Tsym)
for yv in (0.3, 1.0, 2.5):
    numcheck(f'g(T) = coth y0 - y0/sinh^2 y0 at y0={yv}', float(gT.subs(Tsym, sp.coth(yv))), float(sp.coth(yv) - yv/sp.sinh(yv)**2))
S_ent = 8*a_c*gT/(Tsym**2 - 1)
Pt_any = 2*(s**2/ell**2)*(8*sp.pi*G5)/(sp.pi**2*ell*gT)
check('P_t S = 16', Pt_any*S_ent - 16)
area = 2*sp.integrate(ell*4*sp.pi*(ell*sp.sinh(y))**2, (y, 0, y0))        # horizon two-spheres, both sides
check('S = horizon area/(4 G_5)', sp.simplify(((area/(4*G5)) - (8*a_c*(sp.sinh(y0)*sp.cosh(y0) - y0))).rewrite(sp.exp)))
psi = sp.sinh(y)**dl
rad = sp.diff(sp.sinh(y)**4*sp.diff(psi, y), y)/sp.sinh(y)**4 - dl*(dl + 4)*psi - dl*(dl + 3)*psi/sp.sinh(y)**2
check('psi_0 = sinh^delta y solves the radial equation with mu^2 = -delta(delta+3)', rad/psi)
check("psi_0'/psi_0 = delta coth y", sp.diff(psi, y)/psi - dl*sp.coth(y))
# Schroedinger form: psi = sinh^{-3/2} u, dz = dy/sinh y  ->  -u_zz + [9/4 + (15/4) sinh^2 y] u = mu^2 u
uu = sp.Function('u')(y)
mu2 = sp.Symbol('mu2', real=True)
psiS = sp.sinh(y)**sp.Rational(-3, 2)*uu
radS = sp.diff(sp.sinh(y)**4*sp.diff(psiS, y), y)/sp.sinh(y)**4 + mu2*psiS/sp.sinh(y)**2
u_zz = sp.sinh(y)*sp.diff(sp.sinh(y)*sp.diff(uu, y), y)
target = (u_zz - (sp.Rational(9, 4) + sp.Rational(15, 4)*sp.sinh(y)**2)*uu + mu2*uu)
check('Schroedinger potential 9/4 + (15/4) sinh^2 y', radS*sp.sinh(y)**sp.Rational(7, 2) - target)

def mismatch(mu2v, m2v, robin, y0v, eps=1e-4):
    pw = -1.5 + np.sqrt(2.25 - mu2v)
    def rhs(yy, v):
        sh, ch = np.sinh(yy), np.cosh(yy)
        return [v[1], -4*ch/sh*v[1] + m2v*v[0] - mu2v*v[0]/sh**2]
    sol = solve_ivp(rhs, (eps, y0v), [eps**pw, pw*eps**(pw - 1)], rtol=1e-10, atol=1e-14, method='DOP853')
    return sol.y[1, -1]/sol.y[0, -1] - robin

def bound_states(m2v, robin, y0v):
    grid = np.linspace(-8.0, 2.24, 700)
    vals = [mismatch(m, m2v, robin, y0v) for m in grid]
    roots = []
    for a_, b_, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if np.isfinite(fa) and np.isfinite(fb) and fa*fb < 0 and abs(fa) < 50 and abs(fb) < 50:
            roots.append(brentq(lambda m: mismatch(m, m2v, robin, y0v), a_, b_, xtol=1e-12))
    return roots

ok_t, ok_s = True, True
for Tv in (1.01, 1.1, 1.5, 3.0, 10.0):
    y0v = np.arctanh(1/Tv)
    rt = bound_states(0.0, 0.0, y0v)
    ok_t &= (len(rt) == 1 and abs(rt[0]) < 1e-6)
    for dv in (0.01, 0.1, 0.5, 1.0):
        rs_ = bound_states(dv*(dv + 4), Tv*dv, y0v)
        ok_s &= (len(rs_) == 1 and abs(rs_[0] + dv*(dv + 3)) < 1e-6)
check('tensor: mu^2 = 0 is the only bound state (T = 1.01 ... 10)', ok=bool(ok_t))
check('modulus: mu^2 = -delta(delta+3) is the only bound state (delta = 0.01 ... 1)', ok=bool(ok_s))

def Rfun(Tv, dv):
    y0v = np.arctanh(1/Tv)
    return (quad(lambda q_: (np.sinh(q_)/np.sinh(y0v))**(2 + 2*dv), 0, y0v)[0]
            / quad(lambda q_: (np.sinh(q_)/np.sinh(y0v))**2, 0, y0v)[0])
numcheck('R(T->1, delta) = 1/(1+delta)', Rfun(1.00001, 0.1), 1/1.1, tol=2e-3)
gnum = lambda Tv: float(Tv - (Tv**2 - 1)*np.arctanh(1/Tv))
xv = 0.05
numcheck('g = 1 - x^2 [ln(2/x) - 1/2] at small x = H ell', gnum(np.sqrt(1 + xv**2)), 1 - xv**2*(np.log(2/xv) - 0.5), tol=1e-4)
xv = 200.0
numcheck('g = 2/(3x) at large x', gnum(np.sqrt(1 + xv**2))*xv, 2/3, tol=1e-4)

print('== 11. Exponential superpotential (App. D) ==')
P, bb = sp.symbols('P betabar', positive=True)      # a ~ (r0 - r)^P with P = 3/betabar^2
xb = sp.Symbol('x_b', positive=True)
xx = sp.Symbol('xx', positive=True)
Fexp = 2*sp.integrate((xx/xb)**(2*P), (xx, 0, xb), conds='none')
ell_exp = xb/P
epsE_exp = sp.simplify(3*(1 - Fexp/ell_exp))
check('eps_E = 3/(2P+1) = 3 betabar^2/(6 + betabar^2)', epsE_exp.subs(P, 3/bb**2) - 3*bb**2/(6 + bb**2))
check('p_E = 1/3 + 2/betabar^2', 1/epsE_exp.subs(P, 3/bb**2) - (sp.Rational(1, 3) + 2/bb**2))
nT = sp.simplify((-2*epsE_exp/(1 - epsE_exp)).subs(P, 3/bb**2))
check('exact tilt n_T = -3 betabar^2/(3 - betabar^2)', nT + 3*bb**2/(3 - bb**2))
bK, DK, TK = sp.symbols('b Delta T', positive=True)
check('Koyama-Takahashi: (3 Delta+8)/(Delta+2) with Delta = 4b^2-8/3 equals the tilt for betabar^2 = 18 b^2',
      sp.simplify(((3*DK + 8)/(DK + 2)).subs(DK, 4*bK**2 - sp.Rational(8, 3)) - nT.subs(bb, sp.sqrt(18)*bK)))
check('Koyama-Takahashi: brane-time power 2/(3 Delta+8) = 3/betabar^2',
      sp.simplify((2/(3*DK + 8)).subs(DK, 4*bK**2 - sp.Rational(8, 3)) - (3/bb**2).subs(bb, sp.sqrt(18)*bK)))
Wk = sp.Function('W')(ph)
Wexp = sp.exp(-sp.sqrt(2)*bK*kap*ph)
Vexp = sp.diff(Wexp, ph)**2/8 - kap**2*Wexp**2/6
check('V = (kappa^2 Delta/16) W^2 for W ~ exp(-sqrt2 b kappa phi)', sp.simplify(Vexp/Wexp**2 - kap**2*(4*bK**2 - sp.Rational(8, 3))/16))
dKT = (DK/8)*(1/TK**2 - 1)
check('Koyama-Takahashi: |delta/(Delta/8+delta)| = T^2 - 1', sp.simplify(-dKT/(DK/8 + dKT) - (TK**2 - 1)))

def gq(Tv, q):
    sv = np.sqrt(Tv**2 - 1)
    Y0 = np.arcsinh(sv)
    I = quad(lambda Y: np.sinh(Y)**(3*q), Y0, Y0 + 60.0, epsabs=1e-14, epsrel=1e-12)[0]
    return float(abs(3*q + 1)*sv**(-(3*q + 1))*I)
for Tv in (1.05, 1.5, 3.0):
    numcheck(f'g_q(T={Tv}) at q=-1 equals g(T)', gq(Tv, -1.0), gnum(Tv), tol=1e-7)
epsH = 0.02
q_ex = -1/(1 - epsH)
print('   exponential, eps_H = 0.02: g_q/g =', [round(gq(Tv, q_ex)/gnum(Tv), 4) for Tv in (1.05, 1.5, 3.0, 10.0)])

print('== 12. Instanton (Eq. 6.1) ==')
I4 = sp.integrate(sp.sinh(y)**4, (y, 0, y0))
Om4 = sp.Rational(8, 3)*sp.pi**2
k2 = 8*sp.pi*G5
S_bulk = (8*Om4*ell**3/k2)*I4
S_GH = -(8*sp.coth(y0)/(k2*ell))*Om4*ell**4*sp.sinh(y0)**4
S_ten = (6*sp.coth(y0)/(k2*ell))*Om4*ell**4*sp.sinh(y0)**4
check('S_E = -8c (sinh y0 cosh y0 - y0)',
      sp.simplify((S_bulk + S_GH + S_ten + 8*a_c*(sp.sinh(y0)*sp.cosh(y0) - y0)).rewrite(sp.exp)))
for yv in (0.3, 1.0, 2.5):
    numcheck(f'sinh y0 cosh y0 - y0 = T/(T^2-1) - arccoth T at y0={yv}', float(sp.sinh(yv)*sp.cosh(yv) - yv),
             float((Tsym/(Tsym**2 - 1) - sp.acoth(Tsym)).subs(Tsym, sp.coth(yv))))
xs_ = 1e-3
numcheck('small detuning: S/(8c) = 1/(2x) - ln(2/x)/2 + 1/4', float((Tsym/(Tsym**2 - 1) - sp.acoth(Tsym)).subs(Tsym, 1 + xs_)),
         1/(2*xs_) - np.log(2/xs_)/2 + 0.25, tol=1e-5)

print('== 13. Worked examples with the exact F (Table 1) ==')
def observables(Wn, Wpn, phi_fp, phi_out, Ns=(50, 55, 60)):
    """kappa = 1; ell = 6/W; beta = -3 W'/W; dF/dphi = -2 (F - ell)/beta."""
    beta_n = lambda q_: -3*Wpn(q_)/Wn(q_)
    ell_n = lambda q_: 6/Wn(q_)
    rhs = lambda q_, F_: -2*(F_ - ell_n(q_))/beta_n(q_)
    F_init = ell_n(phi_fp)*(1 - beta_n(phi_fp)**2/6)
    sol = solve_ivp(rhs, (phi_fp, phi_out), [F_init], method='Radau', rtol=1e-11, atol=1e-13, dense_output=True)
    Fn = lambda q_: sol.sol(q_)[0]
    eps = lambda q_: 3*(1 - Fn(q_)/ell_n(q_))
    grid = np.linspace(phi_fp, phi_out, 40001)
    e = np.array([eps(q_) - 1 for q_ in grid])
    i = np.where(np.sign(e[:-1]) != np.sign(e[1:]))[0][0]
    phi_end = brentq(lambda q_: eps(q_) - 1, grid[i], grid[i + 1])
    back = solve_ivp(lambda N_, q_: [-beta_n(q_[0])*Fn(q_[0])/ell_n(q_[0])], (0, max(Ns) + 2), [phi_end],
                     method='Radau', rtol=1e-11, atol=1e-13, dense_output=True)
    out = []
    for N_ in Ns:
        h = 1e-3
        le = lambda m: np.log(eps(back.sol(m)[0]))
        ns = lambda m: 1 - 2*eps(back.sol(m)[0]) - (le(m - h) - le(m + h))/(2*h)
        pN = back.sol(N_)[0]
        dbeta = (beta_n(pN + 1e-5) - beta_n(pN - 1e-5))/2e-5
        out.append((N_, ns(N_), 16*eps(pN), ns(N_ - 0.5) - ns(N_ + 0.5),
                    1 - 2*dbeta - beta_n(pN)**2, 8*beta_n(pN)**2, dbeta))
    return out

for g2, name in ((2/3, 'gamma^2 = 2/3'), (3/4, 'gamma^2 = 3/4')):
    gg = np.sqrt(g2)
    res = observables(lambda q_: 1 - np.exp(-gg*q_), lambda q_: gg*np.exp(-gg*q_), 14.0/gg, 0.3)
    for N_, ns, rr, al, nsb, rb_, db_ in res:
        print(f'   exponential class, {name}: N={N_}  n_s={ns:.4f}  r={rr:.5f}  alpha_s={al:.1e}'
              f'   [beta formulas: {nsb:.4f}, {rb_:.5f};  large-N: {1 - 2/N_:.4f}, {8/(g2*N_**2):.5f}]')
    numcheck(f'{name}: exact n_s(N=55) against -2 beta\' - beta^2', res[1][1], res[1][4], tol=5e-4)
    numcheck(f'{name}: exact r(N=55) against 8 beta^2', res[1][2], res[1][5], tol=3e-2)
for d_, b_ in ((0.012, 0.01), (0.015, 0.01)):
    Wl = lambda q_, d_=d_, b_=b_: np.exp(-(d_*q_**2/6 + b_*q_**6/18))      # beta = d phi + b phi^5
    Wlp = lambda q_, d_=d_, b_=b_: -(d_*q_/3 + b_*q_**5/3)*Wl(q_)
    for N_, ns, rr, al, nsb, rb_, db_ in observables(Wl, Wlp, 1e-4, 5.0):
        lead = 1 - 2*d_*(1 + 5/(np.exp(4*d_*N_) - 1))
        print(f'   linear class, beta = {d_} phi + {b_} phi^5: N={N_}  n_s={ns:.4f}  r={rr:.1e}  alpha_s={al:.1e}   [leading {lead:.4f}]'
              f"   beta'/delta at the pivot = {db_/d_:.3f}  (Eq. 4.3 bracket: {1 + 5/(np.exp(4*d_*N_) - 1):.3f})")
Wq = lambda q_: np.exp(-q_**3/9)                                          # beta = phi^2
Wqp = lambda q_: -(q_**2/3)*Wq(q_)
for N_, ns, rr, al, nsb, rb_, db_ in observables(Wq, Wqp, 2e-3, 3.0):
    print(f'   monomial class, beta = phi^2: N={N_}  n_s={ns:.4f}  r={rr:.1e}   [leading {1 - 4/N_:.4f}]')

# end of inflation: eps_H = beta^2/3 = 1 (brane frame) against eps_E = 1 (Einstein frame), plateau examples
for g2 in (2/3, 3/4):
    gg = np.sqrt(g2)
    W_e = lambda q_: 1 - np.exp(-gg*q_)
    b_e = lambda q_: -3*gg/(np.exp(gg*q_) - 1)
    l_e = lambda q_: 6/W_e(q_)
    stop = lambda A_, y_: 3*(1 - y_[1]/l_e(y_[0])) - 1.3
    stop.terminal = True
    run = solve_ivp(lambda A_, y_: [b_e(y_[0]), -2*(y_[1] - l_e(y_[0])), l_e(y_[0])/y_[1]], [0, 5000],
                    [9.0, l_e(9.0)*(1 - b_e(9.0)**2/6), 0.0], rtol=1e-10, atol=1e-12, dense_output=True, events=stop)
    Ag = np.linspace(0, run.t[-1], 400001)
    pg, Fg, Ng = run.sol(Ag)
    eE, eH = 3*(1 - Fg/l_e(pg)), b_e(pg)**2/3
    iE, iH = int(np.argmax(eE >= 1)), int(np.argmax(eH >= 1))
    ip = int(np.argmin(abs(Ng - (Ng[iE] - 55))))
    print(f'   gamma^2 = {g2:.3f}: eps_E = {eE[iH]:.2f} when beta^2 = 3;  eps_E = 1 is reached {Ng[iE] - Ng[iH]:.2f} Einstein-frame e-folds later;'
          f'  N = 55 (Einstein frame, to eps_E = 1) = {Ag[iH] - Ag[ip]:.2f} brane-frame e-folds to beta^2 = 3')
    check(f'gamma^2 = {g2:.3f}: the two end conditions and e-fold counts differ by less than half an e-fold',
          ok=bool(0 < 55 - (Ag[iH] - Ag[ip]) < 0.5))

print('== 14. Remaining equations, in the variables of the paper (kappa absorbed in phi and W) ==')
fp_ = sp.Symbol('phi', real=True)
Wp = sp.Function('W')(fp_)
betap = -3*sp.diff(Wp, fp_)/Wp
ellp = 6/Wp
kk = sp.Symbol('kappa', positive=True)
cp = sp.pi**2*ellp**3/kk**2
check('d ln c/dA = beta^2  (below Eq. 2.4)', sp.diff(sp.log(cp), fp_)*betap - betap**2)

sig, Wb2 = sp.symbols('sigma W_b', positive=True)
sol_rdd = sp.solve(sp.Eq(Ktt.subs(Ap, -Wb2/6), sig/6), rdd)[0]          # (tau tau) junction condition, kappa = 1
check('Eq. (A.2)', sol_rdd - sp.sqrt(1 + rd**2)*(sp.sqrt(1 + rd**2)*Wb2 - sig)/6)

M_, F0_, T_ = sp.symbols('M F_0 T', positive=True)
VE_lead = M_**2*F0_*(T_*Wp - Wp)/ellp**2                                  # Eq. (3.4) with F = ell, sigma = T W
check('Eq. (3.5): V_E = (T-1) M^2 F_0 W^3/36', VE_lead - (T_ - 1)*M_**2*F0_*Wp**3/36)
Ht2 = sp.simplify(VE_lead/(3*M_**2))
check('Eq. (4.2): P_t = 2 H_E^2/(pi^2 M^2) = 4 (T-1)/c  with M^2 = F_0/kappa^2', 2*Ht2/(sp.pi**2*F0_/kk**2) - 4*(T_ - 1)/cp)

# linear class with an exit term, Eq. (4.3); N = number of e-folds before the end, x -> infinity at N -> 0
for qv in (2, 3, 5):
    xq, dq, bq2, Nq, nq = sp.symbols('x delta b N n', positive=True)
    E = (qv - 1)*nq*dq*Nq/3
    x_of_N = ((dq/bq2)/(sp.exp(E) - 1))**sp.Rational(1, qv - 1)
    beta_x = dq*xq + bq2*xq**qv
    check(f'linear class q={qv}: x(N) solves dx/dN = -(n/3)(delta x + b x^q)',
          sp.simplify((sp.diff(x_of_N, Nq) + nq*beta_x.subs(xq, x_of_N)/3)/x_of_N))
    check(f"Eq. (4.3), q={qv}: beta'(x(N)) = delta [1 + q/(e^E - 1)]",
          sp.simplify(sp.diff(beta_x, xq).subs(xq, x_of_N) - dq*(1 + qv/(sp.exp(E) - 1))))

# Eq. (4.8) <-> (4.11)
c_s, g_s, rho_s, b_s = sp.symbols('c g varrho beta', positive=True)
S_s = 8*c_s*g_s/(T_**2 - 1)
check('Eq. (4.11) without the factor C_delta^2: (T^2-1)/(4 c g varrho beta^2) = 2/(varrho beta^2 S)', (T_**2 - 1)/(4*c_s*g_s*rho_s*b_s**2) - 1/((b_s**2*rho_s/2)*S_s))
check('Eq. (4.11): P_t = 16/S', 2*(T_**2 - 1)/(c_s*g_s) - 16/S_s)
numcheck('H ell = 1/sinh y0 = sqrt(T^2-1) for coth y0 = T  (Eq. 4.6)', float(1/np.sinh(np.arctanh(1/1.7))), float(np.sqrt(1.7**2 - 1)))

# coordinates (C.1), (C.2) and the metric (D.2)
uu_, yy_, LL, om = sp.symbols('u y L omega', positive=True)
zf, tf = uu_/sp.sinh(yy_), -uu_/sp.tanh(yy_)
J = sp.Matrix([[sp.diff(zf, yy_), sp.diff(zf, uu_)], [sp.diff(tf, yy_), sp.diff(tf, uu_)]])
pull = (J.T*sp.diag(1, -1)*J).applyfunc(sp.simplify)                    # dz^2 - dt^2 in (y, u)
check('Eq. (C.1): dz^2 - dt^2 = (u/sinh y)^2 [dy^2 - sinh^2 y du^2/u^2]',
      (pull - sp.diag(uu_**2/sp.sinh(yy_)**2, -1)).applyfunc(sp.simplify).norm())
conf = (zf/LL)**(-2*om)
Om2 = LL**(2*om)*(uu_/sp.sinh(yy_))**(2*(1 - om))
check('Eq. (D.2): (z/L)^(-2 omega)(dz^2 - dt^2 + dx^2) in the coordinates (C.1)',
      sp.simplify(conf*uu_**2/sp.sinh(yy_)**2/Om2 - 1) + sp.simplify(conf/(Om2*sp.sinh(yy_)**2/uu_**2) - 1))
y0s = sp.Symbol('y_0', positive=True)
check('brane line z = -sqrt(T^2-1) t/T is y = y0 with coth y0 = T', sp.simplify((zf/(-tf)).subs(yy_, y0s) - 1/sp.cosh(y0s)))
numcheck('   ... 1/cosh y0 = sqrt(T^2-1)/T', float(1/np.cosh(np.arctanh(1/1.7))), float(np.sqrt(1.7**2 - 1)/1.7))

# separation of the wave equation, Eq. (D.3) (Eq. C.3 for omega = 1)
psi_f, chi_f = sp.Function('psi')(yy_), sp.Function('chi')(uu_)
kx, mu2s = sp.symbols('k mu2', positive=True)
Om = sp.sqrt(Om2)
sq = Om**5*sp.sinh(yy_)**4/uu_**4
h_ = psi_f*chi_f
box = (sp.diff(sq/Om**2*sp.diff(h_, yy_), yy_)
       - sp.diff(sq/Om**2*uu_**2/sp.sinh(yy_)**2*sp.diff(h_, uu_), uu_)
       - sq/Om**2*uu_**2/sp.sinh(yy_)**2*kx**2*h_)/sq
E1 = sp.diff(sp.sinh(yy_)**(3*om + 1)*sp.diff(psi_f, yy_), yy_)/sp.sinh(yy_)**(3*om - 1) + mu2s*psi_f
E2 = sp.diff(chi_f, uu_, 2) - (3*om - 1)/uu_*sp.diff(chi_f, uu_) + (kx**2 + mu2s/uu_**2)*chi_f
check('Eq. (D.3): the massless wave equation in the metric (D.2) separates as stated',
      sp.simplify(sp.expand(box*Om**2*sp.sinh(yy_)**2/uu_**2 - (chi_f*E1/uu_**2 - psi_f*E2))))

# exponential superpotential: Eqs. (D.1), (D.4)
bbar, ell_s = sp.symbols('betabar ell', positive=True)
check('App. D: F/ell = 2P/(2P+1) = 6/(6 + betabar^2) for e^A ~ (r0 - r)^P, P = 3/betabar^2',
      sp.simplify((Fexp/ell_exp).subs(P, 3/bbar**2) - 6/(6 + bbar**2)))
F_ex = 6*ell_s/(6 + bbar**2)
W_s = 6/ell_s
Wp_s = -bbar*W_s/3
Z_ex = 4*(6 - W_s*F_ex)/(F_ex**2*Wp_s**2)
check('Eq. (D.1): Z = 1 + betabar^2/6', Z_ex - (1 + bbar**2/6))
check('Eq. (D.1): eps_E = 3(1 - F/ell) equals betabar^2/(2Z), the slow-roll parameter of V_E ~ exp(-betabar phi)',
      3*(1 - F_ex/ell_s) - bbar**2/(2*Z_ex))
check('App. D: V = (betabar^2 - 12) W^2/72', sp.simplify((sp.diff(sp.exp(-bbar*fp_/3), fp_)**2/8 - sp.exp(-2*bbar*fp_/3)/6)
                                                          /sp.exp(-2*bbar*fp_/3) - (bbar**2 - 12)/72))
zb = sp.Symbol('z_b', positive=True)
halfF_a2 = (zb/LL)**(-2*om)*LL*(zb/LL)**(1 - om)/(3*om - 1)               # e^{2A_b} F/2 with F = 2L (z_b/L)^(1-omega)/(3 omega-1)
check('App. D: F = 2 e^{-2A_b} Int_{z_b}^inf e^{3A} dz = 2L (z_b/L)^(1-omega)/(3 omega - 1)',
      sp.simplify(sp.diff(halfF_a2, zb) + (zb/LL)**(-3*om)))
I_s = sp.Symbol('I', positive=True)                                       # Int_0^{y0} sinh^(3 omega-1) y dy
norm5 = 2*LL**(3*om)*uu_**(1 - 3*om)*I_s                                  # kappa^2 x (coefficient of the 5D zero-mode action)
norm4 = (2*halfF_a2).subs(zb, uu_/sp.sinh(y0s))                           # kappa^2 M^2 a_E^2 = a^2 F
check('Eq. (D.4): M_eff^2/M^2 = (3 omega-1) I/sinh^(3 omega-1) y0',
      sp.simplify(norm5/norm4 - (3*om - 1)*I_s/sp.sinh(y0s)**(3*om - 1)))
for Tv in (1.05, 1.5, 3.0):
    y0v = np.arctanh(1/Tv)
    om_v = 1/(1 - 0.02)
    g_y = (3*om_v - 1)/np.sinh(y0v)**(3*om_v - 1)*quad(lambda q_: np.sinh(q_)**(3*om_v - 1), 0, y0v)[0]
    numcheck(f'Eq. (D.4) in the coordinate y against the form in Y (sinh Y = 1/sinh y), T={Tv}', g_y, gq(Tv, -om_v), tol=1e-7)

for epsv in (0.02, 0.1):
    om_v = 1/(1 - epsv)
    Tv = 2000.0
    y0v = np.arctanh(1/Tv)
    g_y = (3*om_v - 1)/np.sinh(y0v)**(3*om_v - 1)*quad(lambda q_: np.sinh(q_)**(3*om_v - 1), 0, y0v)[0]
    numcheck(f'g_omega/g -> 1 + eps_H/2 at large T (eps_H = {epsv})', g_y/gnum(Tv), 1 + epsv/2, tol=1e-5)
ratios = [gq(Tv, -1/(1 - 0.02))/gnum(Tv) for Tv in (1.001, 1.01, 1.1, 1.5, 3.0, 10.0, 100.0)]
check('g_omega/g increases monotonically from 1 with T (eps_H = 0.02)',
      ok=bool(all(b_ > a_ for a_, b_ in zip(ratios[:-1], ratios[1:])) and abs(ratios[0] - 1) < 2e-3 and ratios[-1] < 1.01))

# F and Z near a fixed point, Eq. (B.8) and below
Asym, b1, ls = sp.symbols('A beta_1 ell_*', positive=True)
dlt = sp.Symbol('delta', positive=True)
bet_fp = b1*sp.exp(dlt*Asym)
ell_fp2 = ls*(1 + bet_fp**2/(6*dlt))                                       # d ln ell/dA = beta^2/3, to order beta^2
F_fp = ls*(1 + bet_fp**2/(6*dlt*(1 + dlt)))
check('near a fixed point F = ell_* [1 + beta^2/(6 delta (1+delta))] solves dF/dA = -2 (F - ell)',
      sp.simplify(sp.diff(F_fp, Asym) + 2*(F_fp - ell_fp2)))
x_ = sp.Symbol('x_', positive=True)                                        # x_ = beta^2
ratio = (F_fp/ell_fp2).subs(bet_fp**2, x_)
check('  ... so F/ell = 1 - beta^2/(6 + 6 delta) + O(beta^4)', sp.series(ratio, x_, 0, 2).removeO() - (1 - x_/(6*(1 + dlt))))
Z_fp = 6*(1 - ratio)/(x_*ratio**2)                                         # Z = 4(6 - WF)/(F^2 W'^2) with W = 6/ell, W'^2 = beta^2 W^2/9
check('  ... and Z = 1/(1 + delta) = varrho(T -> 1)', sp.limit(Z_fp, x_, 0) - 1/(1 + dlt))

print('== 15. Revision: order-delta factors, local slow-roll argument, bound-state counting ==')
from scipy.special import hankel1, gamma as Gam
# (a) Bunch-Davies normalisation of a field with nu = 3/2 + delta in de Sitter space
for dv in (0.02, 0.2, 0.7):
    nu = 1.5 + dv
    xs = 1e-4                                                              # x = k/(aH) well outside the horizon
    P_exact = xs**3*(np.pi/4)*abs(hankel1(nu, xs))**2/(2*np.pi**2)*(2*np.pi)**2     # P_s/(H/2pi)^2 for unit kinetic norm
    Cd2 = (2**dv*Gam(1.5 + dv)/Gam(1.5))**2
    numcheck(f'late-time spectrum = (H/2pi)^2 C_delta^2 (k/aH)^(-2 delta), delta={dv}', P_exact, Cd2*xs**(-2*dv), tol=1e-6)
dsm = sp.Symbol('delta', positive=True)
Cd2_s = (2**dsm*sp.gamma(sp.Rational(3, 2) + dsm)/sp.gamma(sp.Rational(3, 2)))**2
check('C_delta^2 = 1 + 2 delta (2 - gamma_E - ln 2) + O(delta^2)',
      sp.simplify(sp.diff(Cd2_s, dsm).subs(dsm, 0) - 2*(2 - sp.EulerGamma - sp.log(2))))
# (b) limits of varrho
for dv in (0.05, 0.5):
    numcheck(f'varrho -> 3/(3 + 2 delta) for T -> infinity, delta={dv}', Rfun(3000.0, dv), 3/(3 + 2*dv), tol=1e-5)
rr = [Rfun(Tv, 0.3) for Tv in (1.0005, 1.01, 1.1, 1.5, 3.0, 10.0, 100.0, 3000.0)]
check('varrho grows monotonically with T between its two limits (delta = 0.3)',
      ok=bool(all(b_ > a_ for a_, b_ in zip(rr[:-1], rr[1:])) and rr[0] > 1/1.3 - 1e-3 and rr[-1] < 3/3.6 + 1e-6))
for dv, lo, hi in ((1e-4, 2.459, 2.126),):
    Cd2v = (2**dv*Gam(1.5 + dv)/Gam(1.5))**2
    numcheck('C = C_delta^2/varrho = 1 + 2.46 delta at T -> 1', (Cd2v*(1 + dv) - 1)/dv, lo, tol=1e-3)
    numcheck('C = C_delta^2/varrho = 1 + 2.13 delta at T -> infinity', (Cd2v*(3 + 2*dv)/3 - 1)/dv, hi, tol=1e-3)
# (c) low energy: C_delta^2/varrho against the Stewart-Lyth amplitude with eps_1 -> 0, eps_2 = 2 delta
C_SL = sp.EulerGamma + sp.log(2) - 2
check('T -> 1: C_delta^2 (1+delta) = (1+delta)(1 - C_SL eps_2) + O(delta^2), i.e. the Stewart-Lyth factor',
      sp.simplify(sp.series(Cd2_s*(1 + dsm) - (1 + dsm)*(1 - C_SL*2*dsm), dsm, 0, 2).removeO()))
# (d) local slow-roll data of a general flow: bulk mass and Robin coefficient in terms of beta
bfun = sp.Function('beta')(fp_)
Wgen = sp.exp(-sp.Integral(bfun, fp_)/3)                                   # W'/W = -beta/3
Vgen = sp.diff(Wgen, fp_)**2/8 - Wgen**2/6
b0, b1_, b2_ = sp.symbols('b0 b1 b2', real=True)
def tob(e):
    e = sp.simplify(e.doit())
    return sp.simplify(e.subs(sp.Derivative(bfun, (fp_, 2)), b2_).subs(sp.Derivative(bfun, fp_), b1_).subs(bfun, b0))
m2l2 = tob(sp.diff(Vgen, fp_, 2)*36/Wgen**2)
check("V'' ell^2 = beta'(beta'+4) + beta beta'' - (8/3) beta^2 - (5/3) beta^2 beta' + (2/9) beta^4",
      sp.expand(m2l2 - (b1_*(b1_ + 4) + b0*b2_ - sp.Rational(8, 3)*b0**2 - sp.Rational(5, 3)*b0**2*b1_ + sp.Rational(2, 9)*b0**4)))
robin = tob(-3*sp.diff(Wgen, fp_, 2)/Wgen)
check("Robin coefficient: -(ell/2) sigma''= T (beta' - beta^2/3)", sp.expand(robin - (b1_ - b0**2/3)))
# (e) the dilatation u d/du commutes with the wave operator of AdS in the coordinates (C.1)
ff = sp.Function('f')(yy_, uu_)
def box_ads(h):
    return (sp.diff(sp.sinh(yy_)**4*sp.diff(h, yy_), yy_)/sp.sinh(yy_)**4
            - uu_**4/sp.sinh(yy_)**2*sp.diff(uu_**-2*sp.diff(h, uu_), uu_))
check('[u d/du, Box] = 0 on homogeneous functions (dilatation is an isometry that keeps the brane y = y0)',
      sp.simplify(box_ads(uu_*sp.diff(ff, uu_)) - uu_*sp.diff(box_ads(ff), uu_)))
# (f) Schroedinger form of the scalar radial equation (C.5)
vv = sp.Function('v')(yy_)
psi_s = vv/sp.sinh(yy_)**sp.Rational(3, 2)
rad_s = sp.diff(psi_s, yy_, 2) + 4*sp.cosh(yy_)/sp.sinh(yy_)*sp.diff(psi_s, yy_) - dsm*(dsm + 4)*psi_s + mu2s*psi_s/sp.sinh(yy_)**2
v_xixi = sp.sinh(yy_)*sp.diff(sp.sinh(yy_)*sp.diff(vv, yy_), yy_)          # d/dxi = sinh y d/dy
schr = -v_xixi + (sp.Rational(9, 4) + (sp.Rational(15, 4) + dsm*(dsm + 4))*sp.sinh(yy_)**2)*vv - mu2s*vv
check('scalar radial equation = -v_xixi + [9/4 + (15/4 + delta(delta+4)) sinh^2 y] v - mu^2 v',
      sp.simplify(sp.expand(rad_s*sp.sinh(yy_)**sp.Rational(7, 2) + schr).rewrite(sp.exp)))

print()
if FAILED:
    print('FAILED CHECKS:', FAILED)
    sys.exit(1)
print('All checks passed.')
