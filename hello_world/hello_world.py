from casadi import *

opti = Opti()

x = opti.variable()

opti.minimize((x-2)**2+x)
opti.subject_to(x > 3)

# print("\n\nSolving general OCP")
# fatrop_opts = {}
# opti.solver('fatrop', {}, fatrop_opts)
# sol = opti.solve()
# print(f"Optimal value found: x = {sol.value(x)}")

# print("\n\nSolving QP-OCP")
# fatrop_opts = {'qp':True}
# opti.solver('fatrop', {}, fatrop_opts)
# sol = opti.solve()
# print(f"Optimal value found: x = {sol.value(x)}")

# print("\n\nqpoases")
# qp = {
#     'x':opti.x, 'f':opti.f, 'g':opti.g
# }
# S = qpsol('qpoases', 'qpoases', qp)
# r = S(lbg=3)
# print(f"Optimal value found: x = {r['x']}")

print("\nhpipm")
qp = {
    'x':opti.x, 'f':opti.f, 'g':opti.g
}
S = qpsol('hpipm', 'hpipm', qp)
r = S(lbg=3)
print(f"Optimal value found: x = {r['x']}")