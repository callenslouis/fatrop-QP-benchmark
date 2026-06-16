from benchmark_suite import *

og = OptiGenerator()
og.generate()
og.generate_acados()

# OptiSolver('fatrop').solve(og)
# OptiSolver('fatrop', {'qp':True}).solve(og)
# QpsolSolver('qpoases').solve(og)
# QpsolSolver('osqp').solve(og)
# QpsolSolver('daqp').solve(og)
# QpsolSolver('hpipm').solve(og)
# QpsolSolver('clarabel').solve(og)
# QpsolSolver('qrqp').solve(og)
# QpsolSolver('proxqp').solve(og)

# suite = SolverSuite(['fatrop', 'fatrop-qp'])
# suite = SolverSuite(['hpipm-fast'])
suite = SolverSuite(['fatrop', 'fatrop-qp', 'qpoases', 'proxqp', 'clarabel', 'osqp', 'daqp', 'qrqp', 'hpipm-fast', 'hpipm-robust', 'hpipm-balance'])
suite.solve(og)
suite.print_summary()

# og.small_test()
# og.test_solve_acados()