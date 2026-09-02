import random
import numpy as np
import yaml
import os

SEED_FILE = os.path.join(os.path.dirname(__file__), '.last_seed')

class DimensionSampler():
    def __init__(self, seed=None, use_last_seed=False, save_seed=True):
        if use_last_seed:
            seed = self._load_seed()
        self._seed = seed
        self.save_seed = save_seed
        self.reset()

        # load config file
        config_path = os.path.join(os.path.dirname(__file__), 'dimension_config.yaml')
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.fixed_size = self.config['fixed_size']
        self.regularization = float(self.config.get('hessian_regularization', 0))
        self.enforce_stable_dynamics = bool(self.config.get('enforce_stable_dynamics', False))
        self.stable_dynamics_max_eig = float(self.config.get('stable_dynamics_max_eig', 0.99))

    def _load_seed(self):
        if not os.path.exists(SEED_FILE):
            raise FileNotFoundError(f"No saved seed found at {SEED_FILE}")
        with open(SEED_FILE) as f:
            return int(f.read().strip())

    def _save_seed(self, seed):
        if self.save_seed:
            with open(SEED_FILE, 'w') as f:
                f.write(str(seed))
            
    def reset(self):
        self.reset_dimensions()
        self.reset_matrices()
            
    def reset_dimensions(self):
        # problem dimensions
        self.N = 0
        self.nx = np.array([])
        self.nu = np.array([])
        self.ng_eq = np.array([])
        self.ng_ineq = np.array([])
        
    def reset_matrices(self):
        # inequality constraint bounds
        self.lb = []
        self.ub = []
        
        # linear stage-wise constraint coefficients
        self.dynamics_matrix = []
        self.eq_constr_matrix = []
        self.eq_constr_vec = []
        self.ineq_constr_matrix = []
        
        # quadratic stage-wise cost
        self.quadratic_cost = []
        self.linear_cost = []
        
        # feasible trajectory
        self.x = []
        self.u = []
    
    def sample(self):
        seed = self._seed if self._seed is not None else random.randint(0, 2**31 - 1)
        random.seed(seed)
        np.random.seed(seed)
        self._save_seed(seed)
        self.reset()
        self.sample_sizes()
        # self.sample_matrices()
        self.sample_feasible_matrices()
           
    def _randint_safe(self, low, high):
        """Like np.random.randint(low, high) but returns low when low == high."""
        low = np.asarray(low)
        high = np.asarray(high)
        equal = low >= high
        result = np.where(equal, low, np.random.randint(low, np.maximum(high, low + 1)))
        return result if result.ndim > 0 else int(result)

    def sample_sizes(self):
        self.N = random.randint(self.config['lower_bounds']['N'], self.config['upper_bounds']['N'])
        if self.fixed_size:
            self.nx = self._randint_safe([self.config['lower_bounds']['nx']], 
                                [self.config['upper_bounds']['nx']])*np.ones(self.N+1, dtype=np.int64)
            self.nu = self._randint_safe([self.config['lower_bounds']['nu']], 
                                [self.config['upper_bounds']['nu']])*np.ones(self.N+1, dtype=np.int64)
            self.nu[self.N] = 0
            
            max_ng_eq = min(self.config['upper_bounds']['ng_eq'], self.nx[0]*0 + self.nu[0])
            self.ng_eq = self._randint_safe([self.config['lower_bounds']['ng_eq']],
                                           max_ng_eq)*np.ones(self.N+1, dtype=np.int64)
            self.ng_eq[self.N] = self._randint_safe([self.config['lower_bounds']['ng_eq']], 
                                                    min(self.config['upper_bounds']['ng_eq'], self.nx[self.N]))
            
            self.ng_ineq = self._randint_safe([self.config['lower_bounds']['ng_ineq']], 
                                        [self.config['upper_bounds']['ng_ineq']])*np.ones(self.N+1, dtype=np.int64)
        else:
            self.nx = self._randint_safe([self.config['lower_bounds']['nx']]*(self.N+1), 
                                [self.config['upper_bounds']['nx']]*(self.N+1))
            self.nu = self._randint_safe([self.config['lower_bounds']['nu']]*(self.N+1), 
                                [self.config['upper_bounds']['nu']]*(self.N+1))
            self.nu[self.N] = 0
            
            max_ng_eq = np.minimum(np.array([self.config['upper_bounds']['ng_eq']]*(self.N+1)),
                                    0*self.nx + self.nu)
            self.ng_eq = self._randint_safe([self.config['lower_bounds']['ng_eq']]*(self.N+1),
                                            max_ng_eq)
            self.ng_ineq = self._randint_safe([self.config['lower_bounds']['ng_ineq']]*(self.N+1), 
                                        [self.config['upper_bounds']['ng_ineq']]*(self.N+1))
            
        if not self.sizes_sanity_check():
            self.sample_sizes() # try again
            return
            
    def sizes_sanity_check(self):
        total_nb_constraints = np.sum(self.ng_eq) + \
            np.sum(self.ng_ineq) + \
            np.sum(self.nx[1:])
            
        total_nb_vars = np.sum(self.nx) + np.sum(self.nu)
        
        return (total_nb_constraints < total_nb_vars)
    
    def stabilize_dynamics_matrix(self, dynamics_matrix, nx):
        """Rescale the state-transition block (first nx columns) of a
        dynamics matrix [A | B] so that A's spectral radius does not
        exceed self.stable_dynamics_max_eig. Leaves the matrix untouched
        if it is already stable or has no state block (nx == 0)."""
        A = dynamics_matrix[:, :nx]
        if A.shape[0] != A.shape[1]:
            # spectral radius is only well-defined for a square state-transition
            # block; skip stabilization for stages where nx changes
            return dynamics_matrix
        spectral_radius = np.max(np.abs(np.linalg.eigvals(A)))
        if spectral_radius > self.stable_dynamics_max_eig:
            dynamics_matrix = dynamics_matrix.copy()
            dynamics_matrix[:, :nx] *= self.stable_dynamics_max_eig / spectral_radius
        return dynamics_matrix

    def get_random_dynamics_matrix(self, nx_next, nx, nu):
        dynamics_matrix = self.get_random_matrix(nx_next, nx + nu)
        if self.enforce_stable_dynamics:
            dynamics_matrix = self.stabilize_dynamics_matrix(dynamics_matrix, nx)
        return dynamics_matrix

    def sample_matrices(self):
        for k in range(self.N+1 if not self.fixed_size else 1):
            # constraints
            if k < self.N:
                self.dynamics_matrix.append(
                    self.get_random_matrix(self.nx[k+1], 
                                           self.nx[k]+self.nu[k]))
            self.eq_constr_matrix.append(
                self.get_random_matrix(self.ng_eq[k], 
                                       self.nx[k]+self.nu[k]))
            self.ineq_constr_matrix.append(
                self.get_random_matrix(self.ng_ineq[k], self.nx[k]+self.nu[k]))
            self.lb.append(
                self.get_random_matrix(self.ng_ineq[k], 1,
                                       min_val=self.config['lower_bounds']['lb'],
                                       max_val=self.config['upper_bounds']['lb']))
            self.ub.append(
                self.get_random_matrix(self.ng_ineq[k], 1,
                                       min_val=self.config['lower_bounds']['ub'],
                                       max_val=self.config['upper_bounds']['ub']))
                
            # objective terms
            self.quadratic_cost.append(
                self.get_random_matrix(self.nx[k]+self.nu[k], 
                                       self.nx[k]+self.nu[k],
                                       pos_def=True))
            self.linear_cost.append(
                self.get_random_matrix(1, self.nx[k]+self.nu[k]))
            
        if self.fixed_size:
            for k in range(1, self.N+1):
                # constraints
                if k < self.N:
                    self.dynamics_matrix.append(self.dynamics_matrix[0])
                self.eq_constr_matrix.append(self.eq_constr_matrix[0])
                self.ineq_constr_matrix.append(self.ineq_constr_matrix[0])
                self.lb.append(
                    self.get_random_matrix(self.ng_ineq[k], 1,
                                        min_val=self.config['lower_bounds']['lb'],
                                        max_val=self.config['upper_bounds']['lb']))
                self.ub.append(
                    self.get_random_matrix(self.ng_ineq[k], 1,
                                        min_val=self.config['lower_bounds']['ub'],
                                        max_val=self.config['upper_bounds']['ub']))
                    
                # objective terms
                self.quadratic_cost.append(
                    self.get_random_matrix(self.nx[k]+self.nu[k], 
                                        self.nx[k]+self.nu[k],
                                        pos_def=True, regularization=self.regularization))
                self.linear_cost.append(
                    self.get_random_matrix(1, self.nx[k]+self.nu[k]))
            
    def sample_feasible_matrices(self):
        # reset
        self.dynamics_matrix = []
        self.eq_constr_matrix = []
        
        # sample initial state and controls
        self.x.append(self.get_random_vector(self.nx[0]))

        # for fixed_size problems, the middle stages (excluding first and
        # last) all share the same constraint/cost matrices
        shared_dynamics_matrix = None
        shared_eq_constr_matrix = None
        shared_ineq_constr_matrix = None
        shared_quadratic_cost = None
        shared_linear_cost = None
        if self.fixed_size and self.N > 1:
            shared_dynamics_matrix = self.get_random_dynamics_matrix(
                self.nx[2], self.nx[1], self.nu[1])
            shared_eq_constr_matrix = self.get_random_matrix(
                self.ng_eq[1], self.nx[1]+self.nu[1])
            shared_ineq_constr_matrix = self.get_random_matrix(
                self.ng_ineq[1], self.nx[1]+self.nu[1])
            shared_quadratic_cost = (
                self.get_random_matrix(self.nx[1]+self.nu[1],
                                       self.nx[1]+self.nu[1],
                                       pos_def=True, regularization=self.regularization))
            shared_linear_cost = self.get_random_matrix(1, self.nx[1]+self.nu[1])

        for k in range(self.N+1):
            self.u.append(self.get_random_vector(self.nu[k]))
            xu = np.vstack([self.x[k], self.u[k]])
            is_shared_stage = self.fixed_size and 1 <= k <= self.N-1

            # dynamics
            if k < self.N:
                self.dynamics_matrix.append(
                    shared_dynamics_matrix if is_shared_stage else
                    self.get_random_dynamics_matrix(self.nx[k+1], self.nx[k], self.nu[k]))
                self.x.append(self.dynamics_matrix[k] @ xu)

            # equality constraints
            self.eq_constr_matrix.append(
                shared_eq_constr_matrix if is_shared_stage else
                self.get_random_matrix(self.ng_eq[k],
                                       self.nx[k]+self.nu[k]))
            self.eq_constr_vec.append(self.eq_constr_matrix[k] @ xu)

            # inequality constraints
            self.ineq_constr_matrix.append(
                shared_ineq_constr_matrix if is_shared_stage else
                self.get_random_matrix(self.ng_ineq[k], self.nx[k]+self.nu[k]))
            g_ineq_val = self.ineq_constr_matrix[k] @ xu
            self.lb.append(g_ineq_val +
                self.get_random_matrix(self.ng_ineq[k], 1,
                                       min_val=self.config['lower_bounds']['lb'],
                                       max_val=self.config['upper_bounds']['lb']))
            self.ub.append(g_ineq_val +
                self.get_random_matrix(self.ng_ineq[k], 1,
                                       min_val=self.config['lower_bounds']['ub'],
                                       max_val=self.config['upper_bounds']['ub']))

            # objective terms
            if is_shared_stage:
                self.quadratic_cost.append(shared_quadratic_cost)
            else:
                self.quadratic_cost.append(
                    self.get_random_matrix(self.nx[k]+self.nu[k],
                                           self.nx[k]+self.nu[k],
                                           pos_def=True, regularization=self.regularization)
                    + 0*1e4*np.eye(self.nx[k] + self.nu[k], self.nx[k] + self.nu[k]))
            self.linear_cost.append(
                shared_linear_cost if is_shared_stage else
                self.get_random_matrix(1, self.nx[k]+self.nu[k]))
        
            
    def get_random_matrix(self, m, n, **kwargs):
        min_val = kwargs.get('min_val', -1)
        max_val = kwargs.get('max_val', 1)
        positive_definite = kwargs.get('pos_def', False)
        
        result = min_val + (max_val - min_val)*np.random.random((m, n))
        if positive_definite:
            assert m == n
            result = result.T @ result
            result += self.regularization * np.eye(m)
            
            eigen_values, _ = np.linalg.eig(result)
            assert len(eigen_values) == 0 or min(eigen_values) > 0
        
        return result
    
    def get_random_vector(self, m, **kwargs):
        return self.get_random_matrix(m, 1, *kwargs)