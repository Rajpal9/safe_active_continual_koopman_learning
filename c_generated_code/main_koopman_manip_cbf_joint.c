/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * The 2-Clause BSD License
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.;
 */


// standard
#include <stdio.h>
#include <stdlib.h>
// acados
#include "acados/utils/print.h"
#include "acados/utils/math.h"
#include "acados_c/ocp_nlp_interface.h"
#include "acados_c/external_function_interface.h"
#include "acados_solver_koopman_manip_cbf_joint.h"

// blasfeo
#include "blasfeo/include/blasfeo_d_aux_ext_dep.h"

#define NX     KOOPMAN_MANIP_CBF_JOINT_NX
#define NP     KOOPMAN_MANIP_CBF_JOINT_NP
#define NU     KOOPMAN_MANIP_CBF_JOINT_NU
#define NBX0   KOOPMAN_MANIP_CBF_JOINT_NBX0


int main()
{

    koopman_manip_cbf_joint_solver_capsule *acados_ocp_capsule = koopman_manip_cbf_joint_acados_create_capsule();
    // there is an opportunity to change the number of shooting intervals in C without new code generation
    int N = KOOPMAN_MANIP_CBF_JOINT_N;
    // allocate the array and fill it accordingly
    double* new_time_steps = NULL;
    int status = koopman_manip_cbf_joint_acados_create_with_discretization(acados_ocp_capsule, N, new_time_steps);

    if (status)
    {
        printf("koopman_manip_cbf_joint_acados_create() returned status %d. Exiting.\n", status);
        exit(1);
    }

    ocp_nlp_config *nlp_config = koopman_manip_cbf_joint_acados_get_nlp_config(acados_ocp_capsule);
    ocp_nlp_dims *nlp_dims = koopman_manip_cbf_joint_acados_get_nlp_dims(acados_ocp_capsule);
    ocp_nlp_in *nlp_in = koopman_manip_cbf_joint_acados_get_nlp_in(acados_ocp_capsule);
    ocp_nlp_out *nlp_out = koopman_manip_cbf_joint_acados_get_nlp_out(acados_ocp_capsule);
    ocp_nlp_solver *nlp_solver = koopman_manip_cbf_joint_acados_get_nlp_solver(acados_ocp_capsule);
    void *nlp_opts = koopman_manip_cbf_joint_acados_get_nlp_opts(acados_ocp_capsule);

    // initial condition
    double lbx0[NBX0];
    double ubx0[NBX0];
    lbx0[0] = 1;
    ubx0[0] = 1;
    lbx0[1] = 0.6235987755982988;
    ubx0[1] = 0.6235987755982988;
    lbx0[2] = 0.8853981633974483;
    ubx0[2] = 0.8853981633974483;
    lbx0[3] = 1.1471975511965975;
    ubx0[3] = 1.1471975511965975;
    lbx0[4] = 0.12629086017444643;
    ubx0[4] = 0.12629086017444643;
    lbx0[5] = 0.041473925888603096;
    ubx0[5] = 0.041473925888603096;
    lbx0[6] = 0.11225788644864672;
    ubx0[6] = 0.11225788644864672;
    lbx0[7] = 0.11809632927179337;
    ubx0[7] = 0.11809632927179337;
    lbx0[8] = -0.4111987948417664;
    ubx0[8] = -0.4111987948417664;
    lbx0[9] = -0.014188215136528015;
    ubx0[9] = -0.014188215136528015;
    lbx0[10] = 0.15368206799030304;
    ubx0[10] = 0.15368206799030304;
    lbx0[11] = 0.1987682729959488;
    ubx0[11] = 0.1987682729959488;
    lbx0[12] = 0.16490605473518372;
    ubx0[12] = 0.16490605473518372;
    lbx0[13] = -0.4316040873527527;
    ubx0[13] = -0.4316040873527527;
    lbx0[14] = 0.2587277591228485;
    ubx0[14] = 0.2587277591228485;
    lbx0[15] = 0.18924520909786224;
    ubx0[15] = 0.18924520909786224;
    lbx0[16] = 0.1257857084274292;
    ubx0[16] = 0.1257857084274292;

    ocp_nlp_constraints_model_set(nlp_config, nlp_dims, nlp_in, 0, "lbx", lbx0);
    ocp_nlp_constraints_model_set(nlp_config, nlp_dims, nlp_in, 0, "ubx", ubx0);

    // initialization for state values
    double x_init[NX];
    x_init[0] = 0.0;
    x_init[1] = 0.0;
    x_init[2] = 0.0;
    x_init[3] = 0.0;
    x_init[4] = 0.0;
    x_init[5] = 0.0;
    x_init[6] = 0.0;
    x_init[7] = 0.0;
    x_init[8] = 0.0;
    x_init[9] = 0.0;
    x_init[10] = 0.0;
    x_init[11] = 0.0;
    x_init[12] = 0.0;
    x_init[13] = 0.0;
    x_init[14] = 0.0;
    x_init[15] = 0.0;
    x_init[16] = 0.0;

    // initial value for control input
    double u0[NU];
    u0[0] = 0.0;
    u0[1] = 0.0;
    u0[2] = 0.0;

    // prepare evaluation
    int NTIMINGS = 1;
    double min_time = 1e12;
    double kkt_norm_inf;
    double elapsed_time;
    int sqp_iter;

    double xtraj[NX * (N+1)];
    double utraj[NU * N];

    // solve ocp in loop
    for (int ii = 0; ii < NTIMINGS; ii++)
    {
        // initialize solution
        for (int i = 0; i < N; i++)
        {
            ocp_nlp_out_set(nlp_config, nlp_dims, nlp_out, i, "x", x_init);
            ocp_nlp_out_set(nlp_config, nlp_dims, nlp_out, i, "u", u0);
        }
        ocp_nlp_out_set(nlp_config, nlp_dims, nlp_out, N, "x", x_init);
        status = koopman_manip_cbf_joint_acados_solve(acados_ocp_capsule);
        ocp_nlp_get(nlp_solver, "time_tot", &elapsed_time);
        min_time = MIN(elapsed_time, min_time);
    }

    /* print solution and statistics */
    for (int ii = 0; ii <= nlp_dims->N; ii++)
        ocp_nlp_out_get(nlp_config, nlp_dims, nlp_out, ii, "x", &xtraj[ii*NX]);
    for (int ii = 0; ii < nlp_dims->N; ii++)
        ocp_nlp_out_get(nlp_config, nlp_dims, nlp_out, ii, "u", &utraj[ii*NU]);

    printf("\n--- xtraj ---\n");
    d_print_exp_tran_mat( NX, N+1, xtraj, NX);
    printf("\n--- utraj ---\n");
    d_print_exp_tran_mat( NU, N, utraj, NU );
    // ocp_nlp_out_print(nlp_solver->dims, nlp_out);

    printf("\nsolved ocp %d times, solution printed above\n\n", NTIMINGS);

    if (status == ACADOS_SUCCESS)
    {
        printf("koopman_manip_cbf_joint_acados_solve(): SUCCESS!\n");
    }
    else
    {
        printf("koopman_manip_cbf_joint_acados_solve() failed with status %d.\n", status);
    }

    // get solution
    ocp_nlp_out_get(nlp_config, nlp_dims, nlp_out, 0, "kkt_norm_inf", &kkt_norm_inf);
    ocp_nlp_get(nlp_solver, "sqp_iter", &sqp_iter);

    koopman_manip_cbf_joint_acados_print_stats(acados_ocp_capsule);

    printf("\nSolver info:\n");
    printf(" SQP iterations %2d\n minimum time for %d solve %f [ms]\n KKT %e\n",
           sqp_iter, NTIMINGS, min_time*1000, kkt_norm_inf);

    // free solver
    status = koopman_manip_cbf_joint_acados_free(acados_ocp_capsule);
    if (status) {
        printf("koopman_manip_cbf_joint_acados_free() returned status %d. \n", status);
    }
    // free solver capsule
    status = koopman_manip_cbf_joint_acados_free_capsule(acados_ocp_capsule);
    if (status) {
        printf("koopman_manip_cbf_joint_acados_free_capsule() returned status %d. \n", status);
    }

    return status;
}
