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

#ifndef ACADOS_SOLVER_koopman_manip_cbf_joint_H_
#define ACADOS_SOLVER_koopman_manip_cbf_joint_H_

#include "acados/utils/types.h"

#include "acados_c/ocp_nlp_interface.h"
#include "acados_c/external_function_interface.h"

#define KOOPMAN_MANIP_CBF_JOINT_NX     17
#define KOOPMAN_MANIP_CBF_JOINT_NZ     0
#define KOOPMAN_MANIP_CBF_JOINT_NU     3
#define KOOPMAN_MANIP_CBF_JOINT_NP     379
#define KOOPMAN_MANIP_CBF_JOINT_NP_GLOBAL     0
#define KOOPMAN_MANIP_CBF_JOINT_NBX    0
#define KOOPMAN_MANIP_CBF_JOINT_NBX0   17
#define KOOPMAN_MANIP_CBF_JOINT_NBU    3
#define KOOPMAN_MANIP_CBF_JOINT_NSBX   0
#define KOOPMAN_MANIP_CBF_JOINT_NSBU   0
#define KOOPMAN_MANIP_CBF_JOINT_NSH    12
#define KOOPMAN_MANIP_CBF_JOINT_NSH0   0
#define KOOPMAN_MANIP_CBF_JOINT_NSG    0
#define KOOPMAN_MANIP_CBF_JOINT_NSPHI  0
#define KOOPMAN_MANIP_CBF_JOINT_NSHN   0
#define KOOPMAN_MANIP_CBF_JOINT_NSGN   0
#define KOOPMAN_MANIP_CBF_JOINT_NSPHIN 0
#define KOOPMAN_MANIP_CBF_JOINT_NSPHI0 0
#define KOOPMAN_MANIP_CBF_JOINT_NSBXN  0
#define KOOPMAN_MANIP_CBF_JOINT_NS     12
#define KOOPMAN_MANIP_CBF_JOINT_NS0    0
#define KOOPMAN_MANIP_CBF_JOINT_NSN    0
#define KOOPMAN_MANIP_CBF_JOINT_NG     12
#define KOOPMAN_MANIP_CBF_JOINT_NBXN   0
#define KOOPMAN_MANIP_CBF_JOINT_NGN    12
#define KOOPMAN_MANIP_CBF_JOINT_NY0    0
#define KOOPMAN_MANIP_CBF_JOINT_NY     0
#define KOOPMAN_MANIP_CBF_JOINT_NYN    0
#define KOOPMAN_MANIP_CBF_JOINT_N      10
#define KOOPMAN_MANIP_CBF_JOINT_NH     24
#define KOOPMAN_MANIP_CBF_JOINT_NHN    12
#define KOOPMAN_MANIP_CBF_JOINT_NH0    0
#define KOOPMAN_MANIP_CBF_JOINT_NPHI0  0
#define KOOPMAN_MANIP_CBF_JOINT_NPHI   0
#define KOOPMAN_MANIP_CBF_JOINT_NPHIN  0
#define KOOPMAN_MANIP_CBF_JOINT_NR     0

#ifdef __cplusplus
extern "C" {
#endif


// ** capsule for solver data **
typedef struct koopman_manip_cbf_joint_solver_capsule
{
    // acados objects
    ocp_nlp_in *nlp_in;
    ocp_nlp_out *nlp_out;
    ocp_nlp_out *sens_out;
    ocp_nlp_solver *nlp_solver;
    void *nlp_opts;
    ocp_nlp_plan_t *nlp_solver_plan;
    ocp_nlp_config *nlp_config;
    ocp_nlp_dims *nlp_dims;

    // number of expected runtime parameters
    unsigned int nlp_np;

    /* external functions */

    // dynamics

    external_function_external_param_casadi *discr_dyn_phi_fun;
    external_function_external_param_casadi *discr_dyn_phi_fun_jac_ut_xt;




    // cost

    external_function_external_param_casadi *ext_cost_fun;
    external_function_external_param_casadi *ext_cost_fun_jac;
    external_function_external_param_casadi *ext_cost_fun_jac_hess;





    external_function_external_param_casadi ext_cost_0_fun;
    external_function_external_param_casadi ext_cost_0_fun_jac;
    external_function_external_param_casadi ext_cost_0_fun_jac_hess;




    external_function_external_param_casadi ext_cost_e_fun;
    external_function_external_param_casadi ext_cost_e_fun_jac;
    external_function_external_param_casadi ext_cost_e_fun_jac_hess;



    // constraints
    external_function_external_param_casadi *nl_constr_h_fun_jac;
    external_function_external_param_casadi *nl_constr_h_fun;






    external_function_external_param_casadi nl_constr_h_e_fun_jac;
    external_function_external_param_casadi nl_constr_h_e_fun;

} koopman_manip_cbf_joint_solver_capsule;

ACADOS_SYMBOL_EXPORT koopman_manip_cbf_joint_solver_capsule * koopman_manip_cbf_joint_acados_create_capsule(void);
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_free_capsule(koopman_manip_cbf_joint_solver_capsule *capsule);

ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_create(koopman_manip_cbf_joint_solver_capsule * capsule);

ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_reset(koopman_manip_cbf_joint_solver_capsule* capsule, int reset_qp_solver_mem);

/**
 * Generic version of koopman_manip_cbf_joint_acados_create which allows to use a different number of shooting intervals than
 * the number used for code generation. If new_time_steps=NULL and n_time_steps matches the number used for code
 * generation, the time-steps from code generation is used.
 */
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_create_with_discretization(koopman_manip_cbf_joint_solver_capsule * capsule, int n_time_steps, double* new_time_steps);
/**
 * Update the time step vector. Number N must be identical to the currently set number of shooting nodes in the
 * nlp_solver_plan. Returns 0 if no error occurred and a otherwise a value other than 0.
 */
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_update_time_steps(koopman_manip_cbf_joint_solver_capsule * capsule, int N, double* new_time_steps);
/**
 * This function is used for updating an already initialized solver with a different number of qp_cond_N.
 */
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_update_qp_solver_cond_N(koopman_manip_cbf_joint_solver_capsule * capsule, int qp_solver_cond_N);
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_update_params(koopman_manip_cbf_joint_solver_capsule * capsule, int stage, double *value, int np);
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_update_params_sparse(koopman_manip_cbf_joint_solver_capsule * capsule, int stage, int *idx, double *p, int n_update);
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_set_p_global_and_precompute_dependencies(koopman_manip_cbf_joint_solver_capsule* capsule, double* data, int data_len);

ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_solve(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT void koopman_manip_cbf_joint_acados_batch_solve(koopman_manip_cbf_joint_solver_capsule ** capsules, int N_batch);
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_free(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT void koopman_manip_cbf_joint_acados_print_stats(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT int koopman_manip_cbf_joint_acados_custom_update(koopman_manip_cbf_joint_solver_capsule* capsule, double* data, int data_len);


ACADOS_SYMBOL_EXPORT ocp_nlp_in *koopman_manip_cbf_joint_acados_get_nlp_in(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_out *koopman_manip_cbf_joint_acados_get_nlp_out(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_out *koopman_manip_cbf_joint_acados_get_sens_out(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_solver *koopman_manip_cbf_joint_acados_get_nlp_solver(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_config *koopman_manip_cbf_joint_acados_get_nlp_config(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT void *koopman_manip_cbf_joint_acados_get_nlp_opts(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_dims *koopman_manip_cbf_joint_acados_get_nlp_dims(koopman_manip_cbf_joint_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_plan_t *koopman_manip_cbf_joint_acados_get_nlp_plan(koopman_manip_cbf_joint_solver_capsule * capsule);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // ACADOS_SOLVER_koopman_manip_cbf_joint_H_
