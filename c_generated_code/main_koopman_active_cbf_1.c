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
#include "acados_solver_koopman_active_cbf_1.h"

// blasfeo
#include "blasfeo/include/blasfeo_d_aux_ext_dep.h"

#define NX     KOOPMAN_ACTIVE_CBF_1_NX
#define NP     KOOPMAN_ACTIVE_CBF_1_NP
#define NU     KOOPMAN_ACTIVE_CBF_1_NU
#define NBX0   KOOPMAN_ACTIVE_CBF_1_NBX0


int main()
{

    koopman_active_cbf_1_solver_capsule *acados_ocp_capsule = koopman_active_cbf_1_acados_create_capsule();
    // there is an opportunity to change the number of shooting intervals in C without new code generation
    int N = KOOPMAN_ACTIVE_CBF_1_N;
    // allocate the array and fill it accordingly
    double* new_time_steps = NULL;
    int status = koopman_active_cbf_1_acados_create_with_discretization(acados_ocp_capsule, N, new_time_steps);

    if (status)
    {
        printf("koopman_active_cbf_1_acados_create() returned status %d. Exiting.\n", status);
        exit(1);
    }

    ocp_nlp_config *nlp_config = koopman_active_cbf_1_acados_get_nlp_config(acados_ocp_capsule);
    ocp_nlp_dims *nlp_dims = koopman_active_cbf_1_acados_get_nlp_dims(acados_ocp_capsule);
    ocp_nlp_in *nlp_in = koopman_active_cbf_1_acados_get_nlp_in(acados_ocp_capsule);
    ocp_nlp_out *nlp_out = koopman_active_cbf_1_acados_get_nlp_out(acados_ocp_capsule);
    ocp_nlp_solver *nlp_solver = koopman_active_cbf_1_acados_get_nlp_solver(acados_ocp_capsule);
    void *nlp_opts = koopman_active_cbf_1_acados_get_nlp_opts(acados_ocp_capsule);

    // initial condition
    double lbx0[NBX0];
    double ubx0[NBX0];
    lbx0[0] = 1;
    ubx0[0] = 1;
    lbx0[1] = 0.4000000000128876;
    ubx0[1] = 0.4000000000128876;
    lbx0[2] = 1.6000000002969428;
    ubx0[2] = 1.6000000002969428;
    lbx0[3] = 0.09999985060982304;
    ubx0[3] = 0.09999985060982304;
    lbx0[4] = 0.10000000488389613;
    ubx0[4] = 0.10000000488389613;
    lbx0[5] = 0.10000005938854294;
    ubx0[5] = 0.10000005938854294;
    lbx0[6] = 0.09997012203430088;
    ubx0[6] = 0.09997012203430088;
    lbx0[7] = -0.5489069819450378;
    ubx0[7] = -0.5489069819450378;
    lbx0[8] = -1.14680814743042;
    ubx0[8] = -1.14680814743042;
    lbx0[9] = -0.5514672994613647;
    ubx0[9] = -0.5514672994613647;
    lbx0[10] = 0.5939690470695496;
    ubx0[10] = 0.5939690470695496;
    lbx0[11] = 1.6316111087799072;
    ubx0[11] = 1.6316111087799072;
    lbx0[12] = 0.6703905463218689;
    ubx0[12] = 0.6703905463218689;
    lbx0[13] = 1.728288650512695;
    ubx0[13] = 1.728288650512695;
    lbx0[14] = 0.2182825803756714;
    ubx0[14] = 0.2182825803756714;
    lbx0[15] = -1.5353368520736694;
    ubx0[15] = -1.5353368520736694;
    lbx0[16] = 0.12099814414978027;
    ubx0[16] = 0.12099814414978027;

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
        status = koopman_active_cbf_1_acados_solve(acados_ocp_capsule);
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
        printf("koopman_active_cbf_1_acados_solve(): SUCCESS!\n");
    }
    else
    {
        printf("koopman_active_cbf_1_acados_solve() failed with status %d.\n", status);
    }

    // get solution
    ocp_nlp_out_get(nlp_config, nlp_dims, nlp_out, 0, "kkt_norm_inf", &kkt_norm_inf);
    ocp_nlp_get(nlp_solver, "sqp_iter", &sqp_iter);

    koopman_active_cbf_1_acados_print_stats(acados_ocp_capsule);

    printf("\nSolver info:\n");
    printf(" SQP iterations %2d\n minimum time for %d solve %f [ms]\n KKT %e\n",
           sqp_iter, NTIMINGS, min_time*1000, kkt_norm_inf);

    // free solver
    status = koopman_active_cbf_1_acados_free(acados_ocp_capsule);
    if (status) {
        printf("koopman_active_cbf_1_acados_free() returned status %d. \n", status);
    }
    // free solver capsule
    status = koopman_active_cbf_1_acados_free_capsule(acados_ocp_capsule);
    if (status) {
        printf("koopman_active_cbf_1_acados_free_capsule() returned status %d. \n", status);
    }

    return status;
}
