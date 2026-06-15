from benchmark_suite import *

og = OptiGenerator()
og.generate()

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
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'qpoases', 'hpipm-fast', 'hpipm-robust', 'proxqp', 'clarabel', 'osqp', 'daqp', 'qrqp'])
suite.solve(og)
suite.print_summary()