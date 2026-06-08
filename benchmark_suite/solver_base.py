class SolverBase:
    def __init__(self, name):
        self.solver_name = name
        self.opts_casadi = {
            'structure_detection':'auto',
            'expand':True,
            'debug':False,
            'detect_simple_bounds':True
        }
        
        
    def solve(self, opti):
        pass
    
class FatropSolver(SolverBase):
    def __init__(self):
        super().__init__("fatrop")
        
    def solve(self, opti):
        opti.solver('fatrop', self.opts_casadi, {})
        sol = opti.solve()
        
class FatropQPSolver(SolverBase):
    def __init__(self):
        super().__init__("fatrop-QP")
        
    def solve(self, opti):
        opti.solver('fatrop', self.opts_casadi, {'qp':True})
        sol = opti.solve()