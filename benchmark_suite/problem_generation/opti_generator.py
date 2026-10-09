from .dimension_sampler import DimensionSampler
import numpy as np
from casadi import *
from acados_template import *
import json
import zstandard as zstd
import yaml

def decompress(zstd_path) -> None:
    """
    Decompress a zstd compressed json file.

    Args:
        zstd_path: Path to the zstd compressed json file.
    """
    dctx = zstd.ZstdDecompressor()
    with open(zstd_path, 'rb') as f:
        decompressed_data = dctx.decompress(f.read())
        json_data = json.loads(decompressed_data.decode('utf-8'))
    return json_data

class OptiGenerator():
    def __init__(self, use_last_seed=False, save_seed=True):
        self.sampler = DimensionSampler(use_last_seed=use_last_seed, save_seed=save_seed)
        self.generated = False
        
        # load config file
        config_path = os.path.join(os.path.dirname(__file__), 'dimension_config.yaml')
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
            
        self.dummy_mode = self.config['dummy_mode']
        self.simple_problem = self.config['simple_problem']
        
    def get_obj_val(self, x_sol):
        assert self.generated
        tmp = Function('tmp', [self.opti.x], [self.opti.f])
        return tmp(x_sol).full().flatten()[0]

    def get_constraint_violation(self, x_sol):
        """Per-constraint violation max(lbg - g, 0, g - ubg) of x_sol, in opti.g
        order (the constraints the qpsol solvers get with self.lbg / self.ubg)."""
        assert self.generated
        # one Function per generated problem, shared by the x_sol of all solvers
        if getattr(self, '_g_fun_opti', None) is not self.opti:
            self._g_fun = Function('g_fun', [self.opti.x], [self.opti.g])
            self._g_fun_opti = self.opti
        g = self._g_fun(x_sol).full().flatten()
        lbg = np.asarray(self.lbg, dtype=float).flatten()
        ubg = np.asarray(self.ubg, dtype=float).flatten()
        return np.maximum(np.maximum(lbg - g, g - ubg), 0.0)

    def generate(self):
        self.sampler.sample()
        if self.dummy_mode:
            self.generate_dummy_example()
            return
        elif self.simple_problem:
            self.generate_simple_example()
            return
            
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
                lbg = np.append(lbg, np.zeros((self.sampler.nx[k+1], 1)))
                ubg = np.append(ubg, np.zeros((self.sampler.nx[k+1], 1)))
            
            # constraints
            if self.sampler.ng_eq[k] > 0:
                self.opti.subject_to(mtimes(self.sampler.eq_constr_matrix[k], ww[k]) - self.sampler.eq_constr_vec[k] == 0)
                lbg = np.append(lbg, np.zeros((self.sampler.ng_eq[k], 1)))
                ubg = np.append(ubg, np.zeros((self.sampler.ng_eq[k], 1)))
            if self.sampler.ng_ineq[k] > 0:
                self.opti.subject_to(self.sampler.lb[k] <= (mtimes(self.sampler.ineq_constr_matrix[k], ww[k]) <= self.sampler.ub[k]))
                lbg = np.append(lbg, self.sampler.lb[k])
                ubg = np.append(ubg, self.sampler.ub[k])
            
            # objective
            obj += 0.5 * transpose(ww[k]) @ self.sampler.quadratic_cost[k] @ ww[k] + self.sampler.linear_cost[k] @ ww[k]
            
        # terminal constraint
        if self.sampler.ng_eq[N] > 0:
            self.opti.subject_to(mtimes(self.sampler.eq_constr_matrix[N], ww[N]) - self.sampler.eq_constr_vec[N] == 0)
            lbg = np.append(lbg, np.zeros((self.sampler.ng_eq[N], 1)))
            ubg = np.append(ubg, np.zeros((self.sampler.ng_eq[N], 1)))
            
        if self.sampler.ng_ineq[N] > 0:
            self.opti.subject_to(self.sampler.lb[N] <= (mtimes(self.sampler.ineq_constr_matrix[N], ww[N]) <= self.sampler.ub[N]))
            lbg = np.append(lbg, self.sampler.lb[N])
            ubg = np.append(ubg, self.sampler.ub[N])
        
        # terminal cost
        obj += 0.5 * transpose(ww[N]) @ self.sampler.quadratic_cost[N] @ ww[N] + self.sampler.linear_cost[N] @ ww[N]
        
        # initial guess
        # for k in range(N):
        #     self.opti.set_initial(xx[k], self.sampler.x[k])
        #     self.opti.set_initial(uu[k], self.sampler.u[k])
        # self.opti.set_initial(xx[N], self.sampler.x[N])
        
        self.opti.minimize(obj)
        self.lbg = lbg
        self.ubg = ubg
        
        self.generated = True
        
    def generate_dummy_example(self):
        # self.opti = Opti()
        
        # x0 = self.opti.variable()
        # u0 = self.opti.variable()
        # x1 = self.opti.variable()
        
        # self.opti.subject_to(x1 - (x0 + u0) == 0)
        # self.opti.subject_to(x0 == 0)
        # self.opti.subject_to(-1 <= (u0 <= 1))
        
        # self.lbg = [0, 0, -1]
        # self.ubg = [0, 0, 1]
        
        # self.opti.minimize(x1)
        
        # # update sampler (used by acados solvers)
        # self.sampler.nx = [1, 1]
        # self.sampler.nu = [1, 0]
        # self.sampler.ng_eq = [1, 0]
        # self.sampler.ng_ineq = [1, 0]
        # self.sampler.N = 1
        # self.sampler.reset_matrices()
        # self.sampler.sample_feasible_matrices() # update matrices with these dimensions
        # self.sampler.dynamics_matrix[0] = np.array([[1, 1]])
        # self.sampler.eq_constr_matrix[0] = np.array([[1, 0]])
        # self.sampler.eq_constr_vec[0] = np.array([0])
        # self.sampler.ineq_constr_matrix[0] = np.array([[0, 1]])
        # self.sampler.lb[0] = np.array([-1])
        # self.sampler.ub[0] = np.array([1])
        
        # self.sampler.quadratic_cost[0] = np.array([[0, 0], [0, 0]])
        # self.sampler.quadratic_cost[1] = np.array([[0]])
        # self.sampler.linear_cost[0] = np.array([0, 0])
        # self.sampler.linear_cost[1] = np.array([1])
        self.opti = Opti()
        
        x0 = self.opti.variable()
        u0 = self.opti.variable()
        x1 = self.opti.variable()
        
        self.opti.subject_to(x1 - (x0 + 2*u0) == 0)
        self.opti.subject_to(x1 == 3)
        self.lbg = [0, 3]
        self.ubg = [0, 3]
        
        # self.opti.minimize((x0-1)**2)
        self.opti.minimize(x0**2 - 2*x0)
        # self.opti.minimize(x0**2)
        
        # update sampler (used by acados solvers)
        self.sampler.nx = [1, 1]
        self.sampler.nu = [1, 0]
        self.sampler.ng_eq = [0, 1]
        self.sampler.ng_ineq = [0, 0]
        self.sampler.N = 1
        self.sampler.reset_matrices()
        self.sampler.sample_feasible_matrices() # update matrices with these dimensions
        self.sampler.dynamics_matrix[0] = np.array([[1, 2]])
        self.sampler.eq_constr_matrix[1] = np.array([[1]])
        self.sampler.eq_constr_vec[1] = np.array([3])
        # self.sampler.ineq_constr_matrix[0] = np.array([[0, 0]])
        # self.sampler.lb[0] = np.array([])
        # self.sampler.ub[0] = np.array([])
        
        # self.sampler.quadratic_cost[0] = np.array([[1, 0], [0, 0]])
        # self.sampler.quadratic_cost[1] = np.array([[0*1]])
        # self.sampler.linear_cost[0] = np.array([-2, 0])
        # self.sampler.linear_cost[1] = np.array([0])
        self.sampler.quadratic_cost[0] = np.array([[2, 0], [0, 0]])
        self.sampler.quadratic_cost[1] = np.array([[0]])
        self.sampler.linear_cost[0] = np.array([-2, 0])
        self.sampler.linear_cost[1] = np.array([0])
        
        self.generated = True
        
    def generate_simple_example(self):
        self.opti = Opti()
        
        # debugging
        # self.sampler.reset()
        # self.sampler.N = 4
        # self.sampler.nx = np.array([2, 2, 2, 2, 2], dtype=np.int64)
        # self.sampler.nu = self.sampler.nx.copy()
        # self.sampler.ng_eq = np.array([0, 0, 0, 0, 0], dtype=np.int64)
        # self.sampler.ng_ineq = np.array([0, 0, 0, 0, 0], dtype=np.int64)
        
        # define variables
        N = self.sampler.N
        xx = []
        uu = []
        nx = self.sampler.nx[0]
        
        # update sampler to fit this structure (used by acados solvers)
        self.sampler.nu = self.sampler.nx.copy(); self.sampler.nu[-1] = 0
        self.sampler.ng_eq = 0*self.sampler.ng_eq
        self.sampler.ng_ineq = 0*self.sampler.ng_ineq
        self.sampler.reset_matrices()
        self.sampler.sample_feasible_matrices() # update matrices with these dimensions
        
        for k in range(N):
            xx.append(self.opti.variable(nx,1))
            uu.append(self.opti.variable(nx,1))
        xx.append(self.opti.variable(nx,1))

        # define constraints and objective
        lbg = []
        ubg = []
        path_constraint_sign = 1
        for k in range(N+1):
            if k < N:
                self.opti.subject_to(xx[k+1] == xx[k] + uu[k])
                lbg = np.append(lbg, np.zeros((nx,1)))
                ubg = np.append(ubg, np.zeros((nx,1)))
                self.sampler.dynamics_matrix[k] = np.zeros((nx, nx + nx))
                self.sampler.dynamics_matrix[k][:nx, :nx] = np.identity(nx)
                self.sampler.dynamics_matrix[k][:nx, nx:2*nx] = np.identity(nx)
            
            if k % 2 == 0:
                self.opti.subject_to(xx[k] - np.arange(nx)*path_constraint_sign == 0)
                lbg = np.append(lbg, np.zeros((nx,1)))
                ubg = np.append(ubg, np.zeros((nx,1)))
                self.sampler.eq_constr_matrix[k] = np.zeros((nx, nx + nx))
                self.sampler.eq_constr_matrix[k][:nx, :nx] = np.identity(nx)
                self.sampler.eq_constr_vec[k] = np.array([np.arange(nx)*path_constraint_sign]).T
                self.sampler.ng_eq[k] = nx
                
                path_constraint_sign = -path_constraint_sign
                
            self.sampler.quadratic_cost[k] = np.zeros((2*nx, 2*nx))
            self.sampler.quadratic_cost[k][nx:2*nx,nx:2*nx] = np.identity(nx)
            self.sampler.linear_cost[k] = np.zeros((1, 2*nx))
                
        self.opti.minimize(sumsqr(hcat(uu)))
        self.lbg = lbg
        self.ubg = ubg
        self.generated = True

    def generate_acados(self):
        """
        Generate an OCP QP using acados_template.
        
        This creates a structured discrete-time QP with stage-wise varying costs,
        dynamics, and constraints that can be solved by HPIPM.
        """
        N = self.sampler.N
        assert self.sampler.fixed_size

        # Create QP problem structure
        qp = AcadosOcpQp(N)
        
        # Set dynamics matrices for each stage
        for k in range(N):
            nx_k = int(self.sampler.nx[k])
            nx_k1 = int(self.sampler.nx[k+1])
            nu_k = int(self.sampler.nu[k])
            
            # Extract A and B with correct dimensions
            A_k = self.sampler.dynamics_matrix[k][:nx_k1, :nx_k]
            B_k = self.sampler.dynamics_matrix[k][:nx_k1, nx_k:nx_k+nu_k]
            
            qp.A[k] = A_k
            qp.B[k] = B_k
            # Set affine dynamics term to zero (purely linear dynamics)
            qp.b[k] = np.zeros(nx_k1)
            
        # set constraints
        for k in range(N):
            nx_k = int(self.sampler.nx[k])
            nu_k = int(self.sampler.nu[k])

            C_k = np.vstack([
                self.sampler.eq_constr_matrix[k][:,:nx_k],
                self.sampler.ineq_constr_matrix[k][:,:nx_k]
            ])
            D_k = np.vstack([
                self.sampler.eq_constr_matrix[k][:,nx_k:nx_k+nu_k],
                self.sampler.ineq_constr_matrix[k][:,nx_k:nx_k+nu_k]
            ])
            lg_k = np.vstack([
                self.sampler.eq_constr_vec[k],
                self.sampler.lb[k]
            ])
            ug_k = np.vstack([
                self.sampler.eq_constr_vec[k],
                self.sampler.ub[k]
            ])

            qp.C[k] = C_k
            qp.D[k] = D_k
            qp.lg[k] = lg_k
            qp.ug[k] = ug_k
            # no slacks are used, so every bound/general-constraint row needs an
            # unslacked (-1) entry in idxs_rev
            qp.idxs_rev[k] = -np.ones(C_k.shape[0], dtype=int)
            
            # all constraints should be enforced, so mask is 1
            qp.lg_mask[k] = np.ones(C_k.shape[0], dtype=int)
            qp.ug_mask[k] = np.ones(C_k.shape[0], dtype=int)

        # terminal constraints
        nx_N = int(self.sampler.nx[N])
        C_N = np.vstack([
            self.sampler.eq_constr_matrix[N][:, :nx_N],
            self.sampler.ineq_constr_matrix[N][:, :nx_N]
        ])
        lg_N = np.vstack([
            self.sampler.eq_constr_vec[N],
            self.sampler.lb[N]
        ])
        ug_N = np.vstack([
            self.sampler.eq_constr_vec[N],
            self.sampler.ub[N]
        ])
        qp.C[N] = C_N
        qp.lg[N] = lg_N
        qp.ug[N] = ug_N
        qp.idxs_rev[N] = -np.ones(C_N.shape[0], dtype=int)
        qp.lg_mask[N] = np.ones(C_N.shape[0], dtype=int)
        qp.ug_mask[N] = np.ones(C_N.shape[0], dtype=int)

        # Set cost matrices for each stage
        for k in range(N+1):
            nx_k = int(self.sampler.nx[k])
            nu_k = int(self.sampler.nu[k])
            
            # Extract quadratic and linear cost for the full state-control vector
            Q_k = self.sampler.quadratic_cost[k][:nx_k, :nx_k]
            q_k = self.sampler.linear_cost[k].flatten()[:nx_k]
            R_k = self.sampler.quadratic_cost[k][nx_k:nx_k+nu_k, nx_k:nx_k+nu_k]
            r_k = self.sampler.linear_cost[k].flatten()[nx_k:nx_k+nu_k]
            S_k = self.sampler.quadratic_cost[k][nx_k:nx_k+nu_k, :nx_k]
            
            qp.Q[k] = Q_k
            qp.q[k] = q_k
            qp.R[k] = R_k
            qp.r[k] = r_k
            qp.S[k] = S_k
        
        # Terminal cost (only on state)
        nx_N = int(self.sampler.nx[N])
        Q_N = self.sampler.quadratic_cost[N][:nx_N, :nx_N]
        q_N = self.sampler.linear_cost[N].flatten()[:nx_N]
        qp.Q_terminal = Q_N
        qp.q_terminal = q_N
        
        # Set initial state
        # qp.x0 = self.sampler.x[0].flatten()
        
        self.ocp_acados = qp
        self.generated = True
        
        return
    
    def test_solve_acados(self):
        """
        Solve the acados OCP QP problem and return solution statistics.
        
        Returns:
            Dictionary containing:
            - status: Solver status (0 = success)
            - iterations: Number of solver iterations
            - cost: Optimal cost value
            - x_opt: State trajectory
            - u_opt: Control trajectory
            - time_tot: Total solve time
        """
        assert self.generated, "OCP not generated. Call generate_acados() first."
        
        # Create solver options
        solver_opts = AcadosOcpQpOptions()
        solver_opts.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        
        # Create and solve with QP solver
        solver = AcadosOcpQpSolver(self.ocp_acados, solver_opts)
        status = solver.solve()        
        print(f"Called solve: status = {status}")
        # return stats
    
    def small_test(self):
        # problem_path = "ocp_qp_benchmark/ocp_qp_dataset_collection/random_qp/prob_0/prob_0.json.zst"
        problem_path = "ocp_qp_dataset_collection/random_qp/prob_0/prob_0.json.zst"
        qp_solver_name = "PARTIAL_CONDENSING_HPIPM"

        # read json data
        if problem_path.endswith(".json.zst"):
            data = decompress(problem_path)
        elif problem_path.endswith(".json"):
            with open(problem_path, 'r') as f:
                data = json.load(f)
        else:
            raise ValueError(f"Unsupported file format for problem data: {problem_path}")

        print(f"Loading json data:\n{data.keys()}")
        qp = AcadosOcpQp.from_json(json_data=data)
        solver_options = AcadosOcpQpOptions()
        solver_options.qp_solver = qp_solver_name

        solver = AcadosOcpQpSolver(qp, solver_options)
        stats = solver.solve()
        iter = solver.get_stats("iter")
        print(f"{qp_solver_name} solved in {iter} iterations with status {stats}")
