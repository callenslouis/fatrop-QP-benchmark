from .dimension_sampler import DimensionSampler
from casadi import *

class OptiGenerator():
    def __init__(self):
        self.sampler = DimensionSampler()
    
    def generate(self):
        self.sampler.sample()
        N = self.sampler.N
        
        opti = Opti()
        
        # define variables
        xx = []
        uu = []
        ww = []
        for k in range(N):
            xx.append(opti.variable(self.sampler.nx[k]))
            uu.append(opti.variable(self.sampler.nu[k]))
            ww.append(vertcat(xx[k], uu[k]))
            
        xx.append(opti.variable(self.sampler.nx[N]))
        assert self.sampler.nu[N] == 0
        ww.append(xx[N])
        
        # define stages
        obj = 0
        for k in range(N):
            # dynamics
            if self.sampler.nx[k+1] > 0:
                opti.subject_to(xx[k+1] == mtimes(self.sampler.dynamics_matrix[k], ww[k]))
            
            # constraints
            if self.sampler.ng_eq[k] > 0:
                opti.subject_to(mtimes(self.sampler.eq_constr_matrix[k], ww[k]) == 0)
            if self.sampler.ng_ineq[k] > 0:
                opti.subject_to(self.sampler.lb[k] <= (mtimes(self.sampler.ineq_constr_matrix[k], ww[k]) <= self.sampler.ub[k]))
            
            # objective
            obj += transpose(ww[k]) @ self.sampler.quadratic_cost[k] @ ww[k] + self.sampler.linear_cost[k] @ ww[k]
            
        # terminal constraint
        if self.sampler.ng_eq[N] > 0:
            opti.subject_to(mtimes(self.sampler.eq_constr_matrix[N], ww[N]) == 0)
        if self.sampler.ng_ineq[N] > 0:
            opti.subject_to(self.sampler.lb[N] <= (mtimes(self.sampler.ineq_constr_matrix[N], ww[N]) <= self.sampler.ub[N]))
        
        
        # terminal cost
        obj += transpose(ww[N]) @ self.sampler.quadratic_cost[N] @ ww[N] + self.sampler.linear_cost[N] @ ww[N]
        
        opti.minimize(obj)
        
        return opti
        