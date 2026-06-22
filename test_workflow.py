from benchmark_suite import *

og = OptiGenerator()
og.generate()
og.generate_acados()


# suite = SolverSuite(['fatrop'])
# suite = SolverSuite(['hpipm-fast-partial'])
# suite = SolverSuite(['fatrop', 'fatrop-qp'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'hpipm-fast', 'hpipm-balance', 'hpipm-robust', 'qpoases', 'proxqp', 'osqp'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'hpipm-fast', 'hpipm-balance', 'hpipm-robust', 'qpoases', 'proxqp', 'osqp', 'qrqp', 'daqp'])
suite = SolverSuite(['fatrop', 'fatrop-qp', 'qpoases', 'proxqp', 'clarabel', 'osqp', 'daqp', 'qrqp', 'hpipm-fast-partial', 'hpipm-fast-full', 'hpipm-robust-partial', 'hpipm-robust-full', 'hpipm-balance-partial', 'hpipm-balance-full'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'qpoases', 'proxqp', 'clarabel', 'osqp', 'daqp', 'qrqp', 'hpipm-fast', 'hpipm-robust', 'hpipm-balance'])


logger = Logger()
for _ in range(100):
    og.generate()
    og.generate_acados()
    suite.solve(og)
    logger.log(suite)

suite.print_summary()
# suite.print_solutions()

logger.print_summary()
plot_time_profile(logger)