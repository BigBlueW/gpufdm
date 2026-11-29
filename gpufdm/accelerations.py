"""FGAircraft force/moment sum + FGAccelerations (JSBSim 1.3.1), batched.

FGAircraft::Run: Force = aero + prop + ground + external + buoyant (ground and buoyant are zero: exact no-ops),
same for moments. FGAccelerations::Run (no hold-down, no gravitational torque, no ground contact → the friction
solver returns before touching anything):
    vPQRidot = Jinv · (M − ω_i × (J · ω_i));      vPQRdot = vPQRidot + ω_i × (Ti2b · Ω)
    vBodyAccel = F · (1/m)
    vUVWdot = vBodyAccel − (ω + 2 Ti2b·Ω) × uvw;  −= Ti2b·(Ω × (Ω × r_i));  += Tec2b · g
    vUVWidot = Tb2i · vBodyAccel + Tec2i · g
Runs last in the frame, on this frame's propagate state, mass properties, forces and gravity.
Reads: forces/fb{x,y,z}-{aero,prop}-lbs, moments/{l,m,n}-{aero,prop}-lbsft, inertia/mass-slugs, _mb/J, _mb/Jinv,
       velocities/{p,q,r,pi,qi,ri}, velocities/{u,v,w}-fps, _prop/Ti2b[i,j], _prop/Tec2b[i,j], _prop/Tec2i[i,j],
       position/eci-{x,y,z}-ft, _inertial/grav[i].
Writes: forces/fb?-total-lbs, moments/?-total-lbsft, accelerations/{p,q,r}dot, {p,q,r}idot, {u,v,w}dot, {u,v,w}idot,
        _acc/body-accel-{x,y,z} (read by FGAuxiliary next frame), forces/fb?-weight-lbs.
"""
from gpufdm import inertial
from gpufdm import jsbmath as JM


def _M(P, key):
    return [[P[f"{key}[{i},{j}]"] for j in range(3)] for i in range(3)]


def aircraft_step(P):
    zero = 0.0 * P["forces/fbx-aero-lbs"]
    for ax in "xyz":
        f = P[f"forces/fb{ax}-aero-lbs"]
        f = f + P[f"forces/fb{ax}-prop-lbs"]
        P[f"forces/fb{ax}-total-lbs"] = f + zero + P.get(f"forces/fb{ax}-external-lbs", zero) + zero
    for ax in "lmn":
        m = P[f"moments/{ax}-aero-lbsft"]
        m = m + P[f"moments/{ax}-prop-lbsft"]
        P[f"moments/{ax}-total-lbsft"] = m + zero + P.get(f"moments/{ax}-external-lbsft", zero) + zero


def step(P):
    F = [P[f"forces/fb{a}-total-lbs"] for a in "xyz"]
    Mo = [P[f"moments/{a}-total-lbsft"] for a in "lmn"]
    J, Jinv = _M(P, "_mb/J"), _M(P, "_mb/Jinv")
    Ti2b, Tec2b, Tec2i = _M(P, "_prop/Ti2b"), _M(P, "_prop/Tec2b"), _M(P, "_prop/Tec2i")
    Tb2i = JM.tr(Ti2b)
    pqri = [P["velocities/pi-rad_sec"], P["velocities/qi-rad_sec"], P["velocities/ri-rad_sec"]]
    pqr = [P["velocities/p-rad_sec"], P["velocities/q-rad_sec"], P["velocities/r-rad_sec"]]
    uvw = [P["velocities/u-fps"], P["velocities/v-fps"], P["velocities/w-fps"]]
    ri = [P["position/eci-x-ft"], P["position/eci-y-ft"], P["position/eci-z-ft"]]
    grav = [P[f"_inertial/grav[{i}]"] for i in range(3)]
    Om = inertial.omega_planet(uvw[0])
    mass = P["inertia/mass-slugs"]

    # CalculatePQRdot
    pqridot = JM.mv(Jinv, JM.sub(Mo, JM.cross(pqri, JM.mv(J, pqri))))
    pqrdot = JM.add(pqridot, JM.cross(pqri, JM.mv(Ti2b, Om)))
    # CalculateUVWdot
    body = JM.sdiv(F, mass)
    uvwdot = JM.sub(body, JM.cross(JM.add(pqr, JM.smul(2.0, JM.mv(Ti2b, Om))), uvw))
    uvwdot = JM.sub(uvwdot, JM.mv(Ti2b, JM.cross(Om, JM.cross(Om, ri))))
    uvwdot = JM.add(uvwdot, JM.mv(Tec2b, grav))
    uvwidot = JM.add(JM.mv(Tb2i, body), JM.mv(Tec2i, grav))

    for i, a in enumerate("pqr"):
        P[f"accelerations/{a}dot-rad_sec2"] = pqrdot[i]
        P[f"accelerations/{a}idot-rad_sec2"] = pqridot[i]
    for i, a in enumerate("uvw"):
        P[f"accelerations/{a}dot-ft_sec2"] = uvwdot[i]
        P[f"accelerations/{a}idot-ft_sec2"] = uvwidot[i]
    for i, a in enumerate("xyz"):
        P[f"_acc/body-accel-{a}"] = body[i]
    # FGAccelerations::GetWeight: mass * (Tec2b * vGravAccel)
    wb = JM.mv(Tec2b, grav)
    for i, a in enumerate("xyz"):
        P[f"forces/fb{a}-weight-lbs"] = mass * wb[i]
