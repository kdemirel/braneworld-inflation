#!/usr/bin/env python3
"""Two checks of the five-dimensional action that do not use the gradient expansion of App. B.

The full action (bulk + Gibbons-Hawking + brane tension, both sides of the Z2 brane) is evaluated
exactly on
    ds^2 = dr^2 + e^{2A(r)} [ -n(eta)^2 d eta^2 + b(eta)^2 dx^2 ],   phi = phi_flow(r),
with the brane at r = t(eta).  (kappa is kept explicit; the paper's W is kappa^2 W here.)

 (i)  Its Euler-Lagrange equations for n, b and t are compared, order by order in time derivatives,
      with those of the low-energy Lagrangian of Eq. (3.1),
          L_red = sqrt(-g) [ f(t) R[g] + (1/2) e^{2A} W (dt)^2 - e^{4A} (lambda - W) ].
      Counting: each eta-derivative carries one power of eps; lambda - W = eps^2 D(t).
 (ii) For lambda = T W the exact solution (2.9), n = b = 1 and dr_b/dtau = -sqrt(T^2-1), is shown to
      make the full action stationary for any T.  This tests the junction conditions (2.6)-(2.9)
      directly from the action, including the signs of the Gibbons-Hawking and tension terms.
Run:  python3 check_reduction.py      (needs sympy; a few minutes)
"""
import sympy as sp

kap, eps = sp.symbols('kappa epsilon', positive=True)
KMAX = 6
n = (sp.Symbol('n0', positive=True),) + sp.symbols('n1:%d' % (KMAX + 1), real=True)   # n, n', n'', ...
b = (sp.Symbol('b0', positive=True),) + sp.symbols('b1:%d' % (KMAX + 1), real=True)
Epos = sp.Symbol('E', positive=True)                  # stands for e^{A(t)}
t = sp.symbols('t0:%d' % (KMAX + 1), real=True)
jets = [n, b, t]
r_ = sp.Symbol('r', real=True)
A, Wr, f, D = sp.Function('A'), sp.Function('W'), sp.Function('f'), sp.Function('D')


def bg(e):
    """background identities along the flow: A' = -kappa^2 W/6, f' = -e^{2A}/kappa^2"""
    for _ in range(6):
        e = e.subs(sp.Derivative(A(t[0]), t[0]), -kap**2*Wr(t[0])/6)
        e = e.subs(sp.Derivative(f(t[0]), t[0]), -sp.exp(2*A(t[0]))/kap**2)
        e = e.doit()
    return e


def Dt(F):
    """total eta-derivative on jet variables (r held fixed)"""
    out = 0
    for q in jets:
        for k in range(KMAX):
            out += q[k + 1]*sp.diff(F, q[k])
    return out


def EL(L, q):
    """Euler-Lagrange expression for a Lagrangian depending on q, q', q''"""
    return sp.diff(L, q[0]) - Dt(sp.diff(L, q[1])) + Dt(Dt(sp.diff(L, q[2])))


R4 = 6*(b[2]/(n[0]**2*b[0]) - n[1]*b[1]/(n[0]**3*b[0]) + b[1]**2/(n[0]**2*b[0]**2))   # Ricci scalar of g
vol = n[0]*b[0]**3

# --- full action -------------------------------------------------------------------------
Ar = A(r_)
norm = sp.sqrt(1 - t[1]**2*sp.exp(-2*Ar)/n[0]**2)
Nr = -1/norm                                       # outward unit normal of the region r > t(eta)
Neta = -t[1]*sp.exp(-2*Ar)/(n[0]**2*norm)
K = sp.exp(-4*Ar)*sp.diff(sp.exp(4*Ar)*Nr, r_) + Dt(vol*Neta)/vol
K = K.subs(r_, t[0]).doit()
K = K.subs(sp.Subs(sp.Derivative(A(r_), r_), r_, t[0]), sp.Derivative(A(t[0]), t[0]))
sqrt_h = sp.exp(3*A(t[0]))*b[0]**3*sp.sqrt(sp.exp(2*A(t[0]))*n[0]**2 - t[1]**2)
lam = Wr(t[0]) + eps**2*D(t[0])
L_full = (f(t[0])*vol*R4                                              # bulk Einstein-Hilbert, R[g] part
          + (2/kap**2)*vol*sp.exp(4*A(t[0]))*sp.Derivative(A(t[0]), t[0])   # rest of the bulk: a boundary term
          + (2/kap**2)*sqrt_h*K                                        # Gibbons-Hawking, both sides
          - sqrt_h*lam)                                                # brane tension
L_red = (f(t[0])*vol*R4
         - sp.Rational(1, 2)*sp.exp(2*A(t[0]))*Wr(t[0])*b[0]**3*t[1]**2/n[0]
         - vol*sp.exp(4*A(t[0]))*eps**2*D(t[0]))

scale = {q[k]: eps**k*q[k] for q in jets for k in range(1, KMAX + 1)}
ok = True
for name, q in (('n', n), ('b', b), ('t', t)):
    diff = bg(EL(L_full, q)) - bg(EL(L_red, q))
    diff = bg(diff).subs(scale, simultaneous=True)
    ser = sp.series(diff, eps, 0, 4).removeO()
    for order in range(4):
        c = sp.simplify(bg(ser.coeff(eps, order)).subs(A(t[0]), sp.log(Epos)))
        good = (c == 0)
        ok &= good
        print(f"[{'ok' if good else 'FAIL'}] {name}-equation, order eps^{order}: full - reduced = {c}")
print('(i) Low-energy action (3.1) verified up to second order in derivatives.' if ok else 'MISMATCH in (i)')

# --- (ii) the exact solution extremises the full action ------------------------------------
T = sp.Symbol('T', positive=True)
sv = sp.sqrt(T**2 - 1)
L_exact = (f(t[0])*vol*R4
           + (2/kap**2)*vol*sp.exp(4*A(t[0]))*sp.Derivative(A(t[0]), t[0])
           + (2/kap**2)*sqrt_h*K
           - sqrt_h*T*Wr(t[0]))


def d_eta(e):
    """eta-derivative along the exact trajectory dt/d eta = -(sqrt(T^2-1)/T) e^{A(t)}"""
    return bg(sp.diff(e, t[0])*(-(sv/T)*sp.exp(A(t[0]))))


traj = {t[1]: -(sv/T)*sp.exp(A(t[0]))}
for k in range(2, KMAX + 1):
    traj[t[k]] = d_eta(traj[t[k - 1]])
flat = {n[0]: 1, b[0]: 1}
flat.update({n[k]: 0 for k in range(1, KMAX + 1)})
flat.update({b[k]: 0 for k in range(1, KMAX + 1)})
ok2 = True
for name, q in (('n', n), ('b', b), ('t', t)):
    e = bg(EL(L_exact, q)).subs(flat).subs(traj)
    e = sp.simplify(bg(e).subs(A(t[0]), sp.log(Epos)))
    good = (e == 0)
    ok2 &= good
    print(f"[{'ok' if good else 'FAIL'}] {name}-equation of the full action on the exact solution: {e}")
print('(ii) The moving brane with lambda = T W is an exact stationary point of the full action.' if ok2 else 'MISMATCH in (ii)')
import sys
sys.exit(0 if (ok and ok2) else 1)
