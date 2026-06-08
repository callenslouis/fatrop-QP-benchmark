from benchmark_suite import *

og = OptiGenerator()
opti = og.generate()

fatrop_solver = FatropSolver()
fatrop_solver.solve(opti)

fatrop_qp_solver = FatropQPSolver()
fatrop_qp_solver.solve(opti)