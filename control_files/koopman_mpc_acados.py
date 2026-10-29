import numpy as np
import casadi as ca
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
import time


class koopmanMPCAcados():
    
    def __init__(self,A,B,C,num_states,u_min,u_max,x_min,x_max,z_init,Tf,Q,QN,R,N_horizon):

        self.A = A
        self.B = B
        self.C = C
        self.num_states = num_states
        self.x_min = x_min
        self.x_max = x_max
        self.u_min = u_min
        self.u_max = u_max
        self.z_init = z_init  # a vector
        self.Tf = Tf
        self.Q = Q
        self.QN = QN
        self.R = R
        self.N_horizon = N_horizon
        


    def get_Koopman_model(self):

        """
        Creates a lifted Koopman system model with constant linear dynamics:
            z_next = A z + B u
            x = C z   (for output tracking or cost)
        """

        A_casadi = ca.MX(np.real(self.A))
        B_casadi = ca.MX(np.real(self.B))
    
        #### added disturbance
          

        nz = A_casadi.shape[0]
        nu = B_casadi.shape[1]


        # nz = self.A.shape[0]
        # nu = self.B.shape[1]

        print("nz shape:",nz,flush=True)
        print("nu shape:",nu,flush=True)

        # Symbolic variables
        z = ca.MX.sym('z', nz)
        u = ca.MX.sym('u', nu)
        # --- IMPORTANT: make parameters a flat vector and reshape for use ---
        np_params = nz*(nz+nu)
        del_K = ca.MX.sym('del_K', np_params)
        
        # split vector into two pieces
        delA_vec = del_K[:nz*nz]
        delB_vec = del_K[nz*nz:]
        
        # reshape back into matrices
        delA_mat = ca.reshape(delA_vec, nz, nz)
        delB_mat = ca.reshape(delB_vec, nz, nu)
        
        # dynamics
        z_next = (A_casadi + delA_mat) @ z + (B_casadi + delB_mat) @ u
        # z_next = self.A @ z + self.B @ u


        # Create CasADi function for RHS
        # f_expl = ca.Function('f_expl', [z, u], [z_next])
        
        # Create Acados model
        model = AcadosModel()
        model.name = "koopman_model"

        model.x = z                             # state
        model.u = u                             # control
        model.p = del_K           # no parameters

        # model.f_expl_expr = z_next
        # model.f_impl_expr = z_next - model.x

        model.disc_dyn_expr = z_next        
        model.f_expl_expr = None
        model.f_impl_expr = None 


        return model    


    def setup_mpc(self):
        
        start_time = time.time()
        ocp = AcadosOcp()
        model = self.get_Koopman_model()
        ocp.model = model

        nz = model.x.size()[0]
        nu = model.u.size()[0] 

        nx =  self.num_states
        ny = nx + nu            

        ocp.dims.N = self.N_horizon

        # Cost setup
        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.cost_type_e = 'LINEAR_LS'

        # W matrix for intermediate stages (ny x ny)
        ocp.cost.W = np.block([[self.Q, np.zeros((nx, nu))], [np.zeros((nu, nx)), self.R]]) 
        ocp.cost.W_e = self.QN   
                                            # W_e matrix for terminal stage (nx x nx)
        ocp.cost.Vx = np.vstack([self.C, np.zeros((nu, nz))])
        ocp.cost.Vu = np.vstack([np.zeros((nx, nu)),np.eye(nu)])
        ocp.cost.Vx_e = self.C                                       # Vx_e for terminal stage (nx x nx)
        ocp.cost.yref = np.zeros(ny)                                 # yref for intermediate stages (ny)
        ocp.cost.yref_e = np.zeros(nx)                               # yref_e for terminal stage (nx)
        ocp.cost.W_0 = ocp.cost.W                                    # W_0: (ny x ny)
        ocp.cost.Vx_0 = ocp.cost.Vx                                  # Vx_0: (ny x nx)
        ocp.cost.Vu_0 = ocp.cost.Vu                                  # Vu_0: (ny x nu)
        ocp.constraints.x0 = self.z_init

        # Input constraints
        if (self.u_min is not None) and (self.u_max is not None):
            ocp.constraints.lbu = self.u_min
            ocp.constraints.ubu = self.u_max
            ocp.constraints.idxbu = np.arange(nu)

        Lx = np.vstack([self.C, -self.C])                   # shape: (2 * nx, nz)
        lh = np.hstack([self.x_min, -self.x_max])           # shape: (2 * nx,)
        uh = np.hstack([self.x_max, -self.x_min])           # shape: (2 * nx,)

        # print("A shape:",self.A.shape)
        # print("B shape:",self.B.shape)
        # print("C shape:",self.C.shape)
        # print("Lx shape:",Lx.shape)
        # print("lh shape:",lh.shape)
        # print("uh shape:",uh.shape)

        # print("Model state size:", ocp.model.x.size())

        # print("lh:", lh)
        # print("uh:", uh)

        ocp.constraints.C = Lx                              # applied to z (model.x)
        ocp.constraints.D = np.zeros((2*nx, nu))            # no effect of u in this constraint
        ocp.constraints.lg = lh
        ocp.constraints.ug = uh

        ocp.solver_options.tf = self.Tf
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        # added for stability
        # ocp.solver_options.qp_solver = 'FULL_CONDENSING_QPOASES'
        ocp.solver_options.regularize_method = 'PROJECT'
        # ocp.solver_options.levenberg_marquardt = 1e-3
        
        
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'DISCRETE'  

        # ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        # ocp.solver_options.nlp_solver_type = 'SQP_RTI'
                # Solver options
        # ocp.solver_options.qp_solver = 'FULL_CONDENSING_QPOASES'


        end_time = time.time()

        print(end_time - start_time)

        # print("C:", ocp.constraints.C.shape)
        # print("D:", ocp.constraints.D.shape)
        # print("ng inferred:", ocp.constraints.C.shape[0])


        # print("Vx_e shape:", ocp.cost.Vx_e.shape)
        # print("W_e shape:", ocp.cost.W_e.shape)

        # assert ocp.cost.Vx_e.shape[0] == ocp.cost.W_e.shape[0], "Mismatch: Vx_e rows != W_e size"
        # assert ocp.cost.Vx_e.shape[1] == nz, "Mismatch: Vx_e columns != model state size"

        # x0 = np.zeros(nz)  # Placeholder; actual x0 will be set during simulation
        # ocp.constraints.idxbx_0 = np.arange(nz)
        # ocp.constraints.lbx_0 = x0
        # ocp.constraints.ubx_0 = x0


        # # # Added by Krishna for specific attitude tracking problem for pointing constraints
        
        ocp.parameter_values = np.zeros(int(nz*(nz+nu)), dtype=float)


        solver = AcadosOcpSolver(ocp)
        
        # solver = AcadosOcpSolver(ocp, json_file='acados_ocp.json')

        return  solver, ocp

