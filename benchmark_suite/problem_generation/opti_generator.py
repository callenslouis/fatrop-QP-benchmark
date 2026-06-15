from .dimension_sampler import DimensionSampler
from casadi import *

class OptiGenerator():
    def __init__(self):
        self.sampler = DimensionSampler()
        self.generated = False
    
    def generate(self):
        self.sampler.sample()
        N = self.sampler.N
        
        self.opti = Opti()
        
        # define variables
        xx = []
        uu = []
        ww = []
        for k in range(N):
            xx.append(self.opti.variable(self.sampler.nx[k]))
            uu.append(self.opti.variable(self.sampler.nu[k]))
            ww.append(vertcat(xx[k], uu[k]))
            
        xx.append(self.opti.variable(self.sampler.nx[N]))
        assert self.sampler.nu[N] == 0
        ww.append(xx[N])
        
        # define stages
        obj = 0
        lbg = np.array([]); ubg = np.array([])
        for k in range(N):
            # dynamics
            if self.sampler.nx[k+1] > 0:
                self.opti.subject_to(xx[k+1] == mtimes(self.sampler.dynamics_matrix[k], ww[k]))
                np.append(lbg, np.zeros((self.sampler.nx[k+1], 1)))
                np.append(ubg, np.zeros((self.sampler.nx[k+1], 1)))
            
            # constraints
            if self.sampler.ng_eq[k] > 0:
                self.opti.subject_to(mtimes(self.sampler.eq_constr_matrix[k], ww[k]) - self.sampler.eq_constr_vec[k] == 0)
                np.append(lbg, np.zeros((self.sampler.ng_eq[k], 1)))
                np.append(ubg, np.zeros((self.sampler.ng_eq[k], 1)))
            if self.sampler.ng_ineq[k] > 0:
                self.opti.subject_to(self.sampler.lb[k] <= (mtimes(self.sampler.ineq_constr_matrix[k], ww[k]) <= self.sampler.ub[k]))
                np.append(lbg, self.sampler.lb[k])
                np.append(ubg, self.sampler.ub[k])
            
            # objective
            obj += transpose(ww[k]) @ self.sampler.quadratic_cost[k] @ ww[k] + self.sampler.linear_cost[k] @ ww[k]
            
        # terminal constraint
        if self.sampler.ng_eq[N] > 0:
            self.opti.subject_to(mtimes(self.sampler.eq_constr_matrix[N], ww[N]) - self.sampler.eq_constr_vec[N] == 0)
            np.append(lbg, np.zeros((self.sampler.ng_eq[N], 1)))
            np.append(ubg, np.zeros((self.sampler.ng_eq[N], 1)))
            
        if self.sampler.ng_ineq[N] > 0:
            self.opti.subject_to(self.sampler.lb[N] <= (mtimes(self.sampler.ineq_constr_matrix[N], ww[N]) <= self.sampler.ub[N]))
            np.append(lbg, self.sampler.lb[N])
            np.append(ubg, self.sampler.ub[N])
        
        # terminal cost
        obj += transpose(ww[N]) @ self.sampler.quadratic_cost[N] @ ww[N] + self.sampler.linear_cost[N] @ ww[N]
        
        # initial guess
        for k in range(N):
            self.opti.set_initial(xx[k], self.sampler.x[k])
            self.opti.set_initial(uu[k], self.sampler.u[k])
        self.opti.set_initial(xx[N], self.sampler.x[N])
        
        self.opti.minimize(obj)
        self.lbg = lbg
        self.ubg = ubg
        
        self.generated = True
        