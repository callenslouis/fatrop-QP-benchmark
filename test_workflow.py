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
suite = SolverSuite(['hpipm-fast'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'qpoases', 'proxqp', 'clarabel', 
#                      'osqp', 'daqp', 'qrqp', 
#                      'hpipm-fast-none', 'hpipm-fast-partial', 'hpipm-fast-full', 
#                      'hpipm-robust-none', 'hpipm-robust-partial', 'hpipm-robust-full', 
#                      'hpipm-balance-none', 'hpipm-balance-partial', 'hpipm-balance-full'])
suite.solve(og)
# suite.print_summary()

# og.small_test()
# og.test_solve_acados()