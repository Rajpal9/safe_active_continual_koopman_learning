"""
Profiling tool to identify the REAL bottlenecks in your control loop
"""

import time
import numpy as np
from collections import defaultdict

class LoopProfiler:
    """Profile each part of your control loop to find bottlenecks"""
    
    def __init__(self):
        self.times = defaultdict(list)
        self.current_section = None
        self.section_start = None
    
    def start(self, section_name):
        """Start timing a section"""
        if self.current_section is not None:
            # End previous section
            self.times[self.current_section].append(time.time() - self.section_start)
        
        self.current_section = section_name
        self.section_start = time.time()
    
    def end(self):
        """End current section"""
        if self.current_section is not None:
            self.times[self.current_section].append(time.time() - self.section_start)
            self.current_section = None
            self.section_start = None
    
    def report(self):
        """Print profiling report"""
        print("\n" + "="*70)
        print("PROFILING REPORT - Where is the time going?")
        print("="*70)
        
        total_time = sum(sum(times) for times in self.times.values())
        
        # Sort by total time
        sorted_sections = sorted(
            self.times.items(),
            key=lambda x: sum(x[1]),
            reverse=True
        )
        
        print(f"\n{'Section':<30} {'Total (ms)':<12} {'Avg (ms)':<12} {'%':<8} {'Calls'}")
        print("-"*70)
        
        for section, times in sorted_sections:
            total = sum(times) * 1000
            avg = np.mean(times) * 1000
            pct = sum(times) / total_time * 100
            calls = len(times)
            print(f"{section:<30} {total:>10.2f}   {avg:>10.2f}   {pct:>6.1f}%  {calls:>6}")
        
        print("-"*70)
        print(f"{'TOTAL':<30} {total_time*1000:>10.2f}")
        print("="*70)
        
        # Recommendations
        print("\nRECOMMENDATIONS:")
        print("-"*70)
        
        top_bottleneck = sorted_sections[0]
        top_name, top_times = top_bottleneck
        top_pct = sum(top_times) / total_time * 100
        
        print(f"🎯 Biggest bottleneck: '{top_name}' ({top_pct:.1f}% of time)")
        
        if 'lift' in top_name.lower():
            print("   → Koopman lifting is slow. Consider:")
            print("     - Use smaller network")
            print("     - Batch operations")
            print("     - Use GPU if available")
        
        if 'adapt' in top_name.lower() or 'network' in top_name.lower():
            print("   → Adaptation network is slow. Consider:")
            print("     - Reduce adapt_window size")
            print("     - Skip adaptation some iterations")
            print("     - Use simpler adaptation model")
        
        if 'toarray' in top_name.lower() or 'sparse' in top_name.lower():
            print("   → Sparse matrix conversions are slow. Consider:")
            print("     - Cache toarray() results")
            print("     - Stay in dense format longer")
            print("     - Update matrices less frequently")
        
        if 'mpc' in top_name.lower() or 'solve' in top_name.lower():
            print("   → MPC solve is slow. Consider:")
            print("     - Reduce prediction horizon N")
            print("     - Reduce max_iter")
            print("     - Relax solver tolerances")
        
        if 'accel' in top_name.lower() or 'dynamics' in top_name.lower():
            print("   → Robot dynamics computation is slow. Consider:")
            print("     - Simplify dynamics model")
            print("     - Cache repeated computations")
        
        print()
        
        return sorted_sections


# Instrumented version of your control loop
def profile_control_loop(
    robot, robot_changed, linear_model, controller_nmpc,
    model_koop_dnn, net_params, adapt_net_params,
    x_ref, x_ref_mpc, lift_function,
    traj_length, adapt_window, N, dt, max_iter,
    robot_pars_changed, time_delay, t_eval, num_joints
):
    """
    Profile version of your control loop
    Run this for ~100 iterations to see where time is spent
    """
    
    profiler = LoopProfiler()
    
    # Pre-allocate arrays
    nz = linear_model.nz
    z_new_dyn = np.zeros((traj_length + 1, nz))
    x_new_dyn = np.zeros((traj_length + 1, 2 * num_joints))
    xt_old = np.zeros((traj_length + 1, 2 * num_joints))
    u = np.zeros((traj_length, num_joints))
    tau_app = np.zeros((traj_length, num_joints))
    
    A = linear_model.A.toarray()
    B = linear_model.B.toarray()
    
    zt_old_dyn = np.zeros((adapt_window, nz))
    del_Z_prime = np.zeros((nz, adapt_window))
    
    forget_factor = 1
    
    # Run for limited iterations to profile
    profile_iters = min(100, traj_length)
    print(f"\nProfiling {profile_iters} iterations...")
    
    for i in range(profile_iters):
        
        # 1. LIFTING
        profiler.start('1_lifting')
        z_new_dyn[i, :] = lift_function(x_new_dyn[i, :], model_koop_dnn, net_params)
        profiler.end()
        
        # 2. ADAPTATION
        if i < adapt_window + 1:
            profiler.start('2_adaptation_skip')
            del_A = np.zeros_like(A)
            del_B = np.zeros_like(B)
            profiler.end()
        else:
            profiler.start('2_adaptation_compute_errors')
            # Get current matrices
            A_current = linear_model.A.toarray()
            B_current = linear_model.B.toarray()
            
            for j in range(adapt_window):
                zt_old_dyn[j, :] = (
                    np.matmul(z_new_dyn[i-adapt_window+j, :], A_current.T) +
                    np.matmul(u[i-adapt_window+j, :], B_current.T)
                )
                del_Z_prime[:, j] = (
                    (forget_factor**(adapt_window-j-1)) *
                    (z_new_dyn[i-adapt_window+j+1, :] - zt_old_dyn[j, :])
                )
            profiler.end()
            
            profiler.start('2_adaptation_network')
            Z_old = z_new_dyn[i-adapt_window:i].T
            U_old = u[i-adapt_window:i].T
            
            from adapt_network import AdaptNet_linear
            adapt_network = AdaptNet_linear(adapt_net_params)
            adapt_network.model_pipeline(Z_old, U_old, del_Z_prime, print_epoch=False)
            del_A, del_B = adapt_network.get_del_matrices()
            profiler.end()
        
        # 3. UPDATE MODEL MATRICES
        profiler.start('3_update_sparse_matrices')
        linear_model.A = scipy.sparse.csc_matrix(linear_model.A.toarray() + del_A)
        linear_model.B = scipy.sparse.csc_matrix(linear_model.B.toarray() + del_B)
        profiler.end()
        
        # 4. MPC SOLVE
        profiler.start('4_mpc_solve')
        controller_nmpc.solve_to_convergence(
            x_ref_mpc[:, i+1:i+2+N],
            z_new_dyn[i, :],
            controller_nmpc.z_init,
            controller_nmpc.u_init,
            max_iter=max_iter,
            eps=1e-3
        )
        profiler.end()
        
        profiler.start('4_mpc_update_guess')
        controller_nmpc.update_initial_guess_()
        u[i, :] = controller_nmpc.cur_u[0, :]
        profiler.end()
        
        # 5. ROBOT DYNAMICS
        profiler.start('5_dynamics_nominal')
        th_ddot_old = robot.accel(
            xt_old[i, 0:num_joints],
            xt_old[i, num_joints:],
            u[i, :]
        )
        xt_old[i+1, num_joints:] = th_ddot_old * dt + xt_old[i, num_joints:]
        xt_old[i+1, :num_joints] = xt_old[i, num_joints:] * dt + xt_old[i, :num_joints]
        profiler.end()
        
        profiler.start('5_dynamics_actual')
        current_robot = robot if t_eval[i] < time_delay else robot_changed
        
        if robot_pars_changed.get('ext_torque'):
            tau_app[i, :] = u[i, :]  # Simplified for profiling
        else:
            tau_app[i, :] = u[i, :]
        
        th_ddot_new = current_robot.accel(
            x_new_dyn[i, 0:num_joints],
            x_new_dyn[i, num_joints:],
            tau_app[i, :]
        )
        x_new_dyn[i+1, num_joints:] = th_ddot_new * dt + x_new_dyn[i, num_joints:]
        x_new_dyn[i+1, :num_joints] = x_new_dyn[i, num_joints:] * dt + x_new_dyn[i, :num_joints]
        profiler.end()
        
        # 6. FORWARD KINEMATICS
        profiler.start('6_forward_kinematics')
        r_adapt = np.array(robot.fkine(x_new_dyn[i, :num_joints]))[:num_joints, 3]
        rd = np.array(current_robot.fkine(x_ref[:num_joints, i]))[:num_joints, 3]
        profiler.end()
        
        # Update params
        adapt_net_params['del_A_prev'] = del_A
        adapt_net_params['del_B_prev'] = del_B
    
    # Print report
    profiler.report()
    
    return profiler


# Simple wrapper to add profiling to existing code
def add_profiling_to_loop():
    """
    Add this to your existing code to profile it
    """
    code = '''
# At the top of your file:
profiler = LoopProfiler()

# In your loop, wrap each section:
for i in range(traj_length):
    
    profiler.start('lifting')
    z_new_dyn[i,:] = lift(x_new_dyn[i,:], model_koop_dnn, net_params)
    profiler.end()
    
    profiler.start('adaptation')
    if i < adapt_window + 1:
        del_A = np.zeros_like(A)
        del_B = np.zeros_like(B)
    else:
        # ... your adaptation code ...
    profiler.end()
    
    profiler.start('sparse_conversion')
    linear_model.A = scipy.sparse.csc_matrix(linear_model.A.toarray() + del_A)
    linear_model.B = scipy.sparse.csc_matrix(linear_model.B.toarray() + del_B)
    profiler.end()
    
    profiler.start('mpc_solve')
    controller_nmpc.solve_to_convergence(...)
    profiler.end()
    
    profiler.start('dynamics')
    # ... your dynamics code ...
    profiler.end()

# After loop:
profiler.report()
'''
    print(code)


if __name__ == "__main__":
    print(__doc__)
    print("\nTo use this profiler:")
    print("1. Import: from profiling_tool import LoopProfiler")
    print("2. Create: profiler = LoopProfiler()")
    print("3. Wrap sections: profiler.start('name'); code; profiler.end()")
    print("4. Report: profiler.report()")
    print("\nOr use profile_control_loop() as a drop-in replacement")
