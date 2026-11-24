//
// Copyright (C) 2026 Lander Vanroye, KU Leuven
//
// INTERNAL header. Not part of the installed public API (only .hpp files are
// installed). Contains the template definitions for MehrotraQpAlgorithm /
// MehrotraQpBuilder declared in fatrop/qp/fatrop_qp.hpp. The OcpType
// instantiation lives in src/ocp/mehrotra_qp.cpp -- user code never needs to
// include this file.
//
#ifndef __fatrop_fatrop_qp_hxx__
#define __fatrop_fatrop_qp_hxx__

#include "fatrop/qp/fatrop_qp.hpp"

#include "fatrop/common/fwd.hpp"
#include "fatrop/common/options.hpp"
#include "fatrop/common/printing.hpp"
#include "fatrop/context/context.hpp"
#include "fatrop/ip_algorithm/fwd.hpp"
#include "fatrop/ip_algorithm/ip_algorithm.hpp"
#include "fatrop/ip_algorithm/ip_data.hpp"
#include "fatrop/ip_algorithm/ip_data.hxx"
#include "fatrop/ip_algorithm/ip_eq_mult_initializer.hpp"
#include "fatrop/ip_algorithm/ip_eq_mult_initializer.hxx"
#include "fatrop/ip_algorithm/ip_initializer.hpp"
#include "fatrop/ip_algorithm/ip_initializer.hxx"
#include "fatrop/ip_algorithm/ip_iterate.hpp"
#include "fatrop/ip_algorithm/ip_iterate.hxx"
#include "fatrop/ip_algorithm/ip_nlp_orig.hpp"
#include "fatrop/ip_algorithm/ip_nlp_orig.hxx"
#include "fatrop/ip_algorithm/ip_timings.hpp"
#include "fatrop/ip_algorithm/pd_solver_orig.hpp"
#include "fatrop/ip_algorithm/pd_system_orig.hpp"
#include "fatrop/linear_algebra/fwd.hpp"
#include "fatrop/linear_algebra/linear_solver.hpp"
#include "fatrop/linear_algebra/linear_solver.hxx"
#include "fatrop/linear_algebra/linear_solver_return_flags.hpp"
#include "fatrop/linear_algebra/vector.hpp"
#include "fatrop/nlp/fwd.hpp"
#include "fatrop/nlp/nlp.hpp"
#include "fatrop/ocp/aug_system_solver.hpp"
#include "fatrop/ocp/pd_solver_orig.hpp"
#include "fatrop/ocp/pd_system_orig.hpp"
#include "fatrop/ocp/problem_info.hpp"

#include "fatrop/linear_algebra/blasfeo_operations.hpp"
#include "fatrop/ocp/type.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <type_traits>
#include <vector>

namespace fatrop
{
    // ---------------------------------------------------------------------------
    // MehrotraQpAlgorithm  -- implementations of the class declared in
    // fatrop/qp/fatrop_qp.hpp.
    // ---------------------------------------------------------------------------

    template <typename ProblemType>
    MehrotraQpAlgorithm<ProblemType>::MehrotraQpAlgorithm(
        const IpDataSp &ipdata, const IpNlpOrigSp &nlp_orig, const PdSolverSp &pd_solver,
        const InitializerSp &initializer, const EqMultInitSp &eq_mult_initializer)
        : ipdata_(ipdata), nlp_orig_(nlp_orig), pd_solver_(pd_solver), initializer_(initializer),
          eq_mult_initializer_(eq_mult_initializer),
          rhs_x_(ipdata->current_iterate().nlp()->nlp_dims().number_of_tangent_variables),
          rhs_s_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints),
          rhs_g_(ipdata->current_iterate().nlp()->nlp_dims().number_of_eq_constraints),
          rhs_cl_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints),
          rhs_cu_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints),
          ds_aff_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints),
          dzl_aff_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints),
          dzu_aff_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints),
          res_x_(ipdata->current_iterate().nlp()->nlp_dims().number_of_tangent_variables),
          res_s_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints),
          res_g_(ipdata->current_iterate().nlp()->nlp_dims().number_of_eq_constraints),
          q0_(ipdata->current_iterate().nlp()->nlp_dims().number_of_tangent_variables),
          c0_(ipdata->current_iterate().nlp()->nlp_dims().number_of_eq_constraints),
          zero_x_(ipdata->current_iterate().nlp()->nlp_dims().number_of_variables),
          zero_s_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints),
          tmp_s_(ipdata->current_iterate().nlp()->nlp_dims().number_of_ineq_constraints)
    {
    }

    // ---------------------------------------------------------------------------
    // QP-only helpers: lean bookkeeping and fused residuals. They only read the
    // iterate through its public accessors and write through its setters, so the
    // shared IpIterate / IpNlpOrig code (also used by the NLP solver) is unchanged.
    // ---------------------------------------------------------------------------
    namespace qp_detail
    {
        static inline void gemv_nt(int m, int n, Scalar alpha_n, Scalar alpha_t,
                                   const MatRealView &A, const VecRealView &x_n, int xi_n,
                                   const VecRealView &x_t, int xi_t, Scalar beta_n, Scalar beta_t,
                                   const VecRealView &y_n, int yi_n, const VecRealView &y_t,
                                   int yi_t, VecRealView &z_n, int zi_n, VecRealView &z_t,
                                   int zi_t)
        {
            // BLASFEO's API is not const-correct; the read-only arguments are not written
            blasfeo_dgemv_nt(m, n, alpha_n, alpha_t, const_cast<MAT *>(&A.mat()), A.ai(), A.aj(),
                             const_cast<VEC *>(&x_n.vec()), x_n.ai() + xi_n,
                             const_cast<VEC *>(&x_t.vec()), x_t.ai() + xi_t, beta_n, beta_t,
                             const_cast<VEC *>(&y_n.vec()), y_n.ai() + yi_n,
                             const_cast<VEC *>(&y_t.vec()), y_t.ai() + yi_t, &z_n.vec(),
                             z_n.ai() + zi_n, &z_t.vec(), z_t.ai() + zi_t);
        }
        static inline void symv_l(int m, Scalar alpha, const MatRealView &A, const VecRealView &x,
                                  int xi, Scalar beta, const VecRealView &y, int yi,
                                  VecRealView &z, int zi)
        {
            blasfeo_dsymv_l(m, alpha, const_cast<MAT *>(&A.mat()), A.ai(), A.aj(),
                            const_cast<VEC *>(&x.vec()), x.ai() + xi, beta,
                            const_cast<VEC *>(&y.vec()), y.ai() + yi, &z.vec(), z.ai() + zi);
        }
    } // namespace qp_detail

    template <typename ProblemType> void MehrotraQpAlgorithm<ProblemType>::build_bound_index_lists()
    {
        IpIterate<ProblemType> &it = ipdata_->current_iterate();
        const auto &lb = it.lower_bounded();
        const auto &ub = it.upper_bounded();
        const Index n = it.primal_s().m();
        idx_lb_.clear();
        idx_ub_.clear();
        for (Index i = 0; i < n; ++i)
        {
            if (lb[i])
                idx_lb_.push_back(i);
            if (ub[i])
                idx_ub_.push_back(i);
        }
    }

    // sum of the complementarity products (for mu) and their max (for the convergence
    // test), in one pass without temporaries; same values as IpIterate::complementarity_*
    template <typename ProblemType>
    Scalar MehrotraQpAlgorithm<ProblemType>::sum_and_max_complementarity(Scalar &max_compl) const
    {
        IpIterate<ProblemType> &it =
            const_cast<IpData<ProblemType> *>(ipdata_.get())->current_iterate();
        const VecRealView &dl = it.delta_lower();
        const VecRealView &du = it.delta_upper();
        const VecRealView &zl = it.dual_bounds_l();
        const VecRealView &zu = it.dual_bounds_u();
        Scalar sum = 0., mx = 0.;
        for (const Index i : idx_lb_)
        {
            const Scalar c = zl(i) * dl(i);
            sum += c;
            mx = std::max(mx, std::abs(c));
        }
        for (const Index i : idx_ub_)
        {
            const Scalar c = zu(i) * du(i);
            sum += c;
            mx = std::max(mx, std::abs(c));
        }
        max_compl = mx;
        return sum;
    }

    // primal and dual fraction-to-boundary step lengths in one pass over the bounded
    // slacks; same formulas as IpIterate::maximum_step_size_primal/_dual
    template <typename ProblemType>
    void MehrotraQpAlgorithm<ProblemType>::max_step_sizes(Scalar tau, const VecRealView &ds,
                                                          const VecRealView &dzl,
                                                          const VecRealView &dzu, Scalar &alpha_pr,
                                                          Scalar &alpha_du) const
    {
        IpIterate<ProblemType> &it =
            const_cast<IpData<ProblemType> *>(ipdata_.get())->current_iterate();
        const VecRealView &dl = it.delta_lower();
        const VecRealView &du = it.delta_upper();
        const VecRealView &zl = it.dual_bounds_l();
        const VecRealView &zu = it.dual_bounds_u();
        // Branch-free form: alpha = min(1, tau * min_{ds<0} dl/(-ds)) = min(1, tau / m) with
        // m = max_i (-ds_i/dl_i); entries moving away from their bound give values <= 0 and
        // cannot attain the max. (The sign tests of the branchy form mispredict often.) dl, du
        // are >= 1e-16 (IpIterate); a zero dual gives +inf (alpha = 0, as before) or NaN, which
        // std::max(m, NaN) ignores.
        Scalar m_pr = 0., m_du = 0.;
        for (const Index i : idx_lb_)
        {
            m_pr = std::max(m_pr, -ds(i) / dl(i));
            m_du = std::max(m_du, -dzl(i) / zl(i));
        }
        for (const Index i : idx_ub_)
        {
            m_pr = std::max(m_pr, ds(i) / du(i));
            m_du = std::max(m_du, -dzu(i) / zu(i));
        }
        alpha_pr = m_pr > tau ? tau / m_pr : 1.;
        alpha_du = m_du > tau ? tau / m_du : 1.;
    }

    // constant terms of the QP residuals: gradient at x = 0 and constraint violation at
    // x = 0, s = 0, through the regular NLP evaluation (once per solve)
    template <typename ProblemType> void MehrotraQpAlgorithm<ProblemType>::compute_constant_terms()
    {
        IpIterate<ProblemType> &curr = ipdata_->current_iterate();
        zero_x_ = 0.;
        zero_s_ = 0.;
        Index status = nlp_orig_->eval_objective_gradient(curr.info(), curr.objective_scale,
                                                          zero_x_, zero_s_, q0_, tmp_s_);
        fatrop_assert_msg(status == 0, "Error in evaluating the gradient of the objective function.");
        status = nlp_orig_->eval_constraint_violation(curr.info(), zero_x_, zero_s_, c0_);
        fatrop_assert_msg(status == 0, "Error in evaluating the constraint violation.");
    }

    // KKT residuals of the current iterate in one pass per stage:
    //   res_x = H ux + q + J^T lam,  res_g = J ux + c - [x_{k+1}; 0; s],
    //   res_s = z_u - z_l - lam_slack
    // (= IpIterate::dual_infeasibility_x / constr_viol / dual_infeasibility_s for a QP).
    // Only the first nu+nx rows of the Hessian/Jacobian blocks are read: the
    // factorization overwrites their last (right-hand side) row.
    template <typename ProblemType> void MehrotraQpAlgorithm<ProblemType>::compute_residuals()
    {
        if constexpr (std::is_same<ProblemType, OcpType>::value)
        {
            using namespace qp_detail;
            IpIterate<ProblemType> &curr = ipdata_->current_iterate();
            const ProblemInfo<ProblemType> &info = curr.info();
            const auto &jac = curr.jacobian();
            const auto &hess = curr.hessian();
            const VecRealView &x = curr.primal_x();
            const VecRealView &s = curr.primal_s();
            const VecRealView &lam = curr.dual_eq();
            const Index K = info.dims.K;
            for (Index k = 0; k < K; ++k)
            {
                const Index nu = info.dims.number_of_tangent_controls[k];
                const Index nx = info.dims.number_of_tangent_states[k];
                const Index nux = nu + nx;
                const Index pu = info.offsets_primal_u[k];
                const Index tu = info.offsets_tangent_u[k];
                // res_x_k = H_k ux_k + q_k
                symv_l(nux, 1.0, hess.RSQrqt[k], x, pu, 1.0, q0_, tu, res_x_, tu);
                // dynamics of stage k-1: d/dx_k (x_k - ...) = I
                if (k > 0)
                    axpy(nx, -1.0, lam, info.offsets_g_eq_dyn[k - 1], res_x_,
                         info.offsets_tangent_x[k], res_x_, info.offsets_tangent_x[k]);
                if (k < K - 1)
                {
                    const Index nx1 = info.dims.number_of_tangent_states[k + 1];
                    const Index og = info.offsets_g_eq_dyn[k];
                    gemv_nt(nux, nx1, 1.0, 1.0, jac.BAbt[k], lam, og, x, pu, 1.0, 1.0, res_x_, tu,
                            c0_, og, res_x_, tu, res_g_, og);
                    axpy(nx1, -1.0, x, info.offsets_primal_x[k + 1], res_g_, og, res_g_, og);
                }
                const Index ng = info.dims.number_of_eq_constraints[k];
                if (ng > 0)
                {
                    const Index og = info.offsets_g_eq_path[k];
                    gemv_nt(nux, ng, 1.0, 1.0, jac.Gg_eqt[k], lam, og, x, pu, 1.0, 1.0, res_x_, tu,
                            c0_, og, res_x_, tu, res_g_, og);
                }
                const Index ngi = info.dims.number_of_ineq_constraints[k];
                if (ngi > 0)
                {
                    const Index og = info.offsets_g_eq_slack[k];
                    gemv_nt(nux, ngi, 1.0, 1.0, jac.Gg_ineqt[k], lam, og, x, pu, 1.0, 1.0, res_x_,
                            tu, c0_, og, res_x_, tu, res_g_, og);
                    axpy(ngi, -1.0, s, info.offsets_slack[k], res_g_, og, res_g_, og);
                }
            }
            res_s_ = curr.dual_bounds_u() - curr.dual_bounds_l() -
                     lam.block(info.number_of_slack_variables, info.offset_g_eq_slack);
            inf_pr_ = norm_inf(res_g_);
            inf_du_ = std::max(norm_inf(res_x_), norm_inf(res_s_));
            if (check_residuals_)
            {
                Scalar dg = 0., dx = 0., ds = 0.;
                for (Index i = 0; i < res_g_.m(); ++i)
                    dg = std::max(dg, std::abs(res_g_(i) - curr.constr_viol()(i)));
                for (Index i = 0; i < res_x_.m(); ++i)
                    dx = std::max(dx, std::abs(res_x_(i) - curr.dual_infeasibility_x()(i)));
                for (Index i = 0; i < res_s_.m(); ++i)
                    ds = std::max(ds, std::abs(res_s_(i) - curr.dual_infeasibility_s()(i)));
                std::cout << "qp_check_residuals it " << iteration_ << ": max|diff| g " << dg
                          << " (|g| " << curr.constr_viol_inf() << "), x " << dx << " (|x| "
                          << curr.dual_infeasibility_x_inf() << "), s " << ds << " (|s| "
                          << curr.dual_infeasibility_s_inf() << ")" << std::endl;
            }
        }
    }

    template <typename ProblemType> void MehrotraQpAlgorithm<ProblemType>::reset()
    {
        ipdata_->reset(false);
        initializer_->reset();
        eq_mult_initializer_->reset();
        iteration_ = 0;
        mu_ = 1.0;
        delta_w_last_ = 0.;
        polishing_ = false;
        polished_ = false;
    }

    template <typename ProblemType>
    const ProblemInfo<ProblemType> &MehrotraQpAlgorithm<ProblemType>::info() const
    {
        return ipdata_->current_iterate().info();
    }

    template <typename ProblemType>
    const VecRealView &MehrotraQpAlgorithm<ProblemType>::solution_primal() const
    {
        return ipdata_->current_iterate().primal_x();
    }

    template <typename ProblemType>
    const VecRealView &MehrotraQpAlgorithm<ProblemType>::solution_dual() const
    {
        return ipdata_->current_iterate().dual_eq();
    }

    template <typename ProblemType> void MehrotraQpAlgorithm<ProblemType>::recompute_mu()
    {
        IpIterate<ProblemType> &it = ipdata_->current_iterate();
        const Index n_bounds = it.number_of_bounds();
        if (n_bounds == 0)
        {
            // pure-equality QP -- no barrier, mu can be 0
            it.set_mu(0.);
            mu_ = 0.;
            return;
        }
        const Scalar sum_compl = lean_bookkeeping_
                                     ? sum_and_max_complementarity(inf_compl_)
                                     : sum(it.complementarity_l()) + sum(it.complementarity_u());
        const Scalar new_mu = std::max(sum_compl / static_cast<Scalar>(n_bounds), 0.);
        it.set_mu(new_mu);
        mu_ = new_mu;
    }

    template <typename ProblemType>
    Scalar MehrotraQpAlgorithm<ProblemType>::compute_mu_aff(
        Scalar alpha_pr, Scalar alpha_du, const VecRealView &ds_aff,
        const VecRealView &dzl_aff, const VecRealView &dzu_aff) const
    {
        IpIterate<ProblemType> &it =
            const_cast<IpData<ProblemType> *>(ipdata_.get())->current_iterate();
        const Index n = it.primal_s().m();
        const auto &lb = it.lower_bounded();
        const auto &ub = it.upper_bounded();
        const VecRealView &dl = it.delta_lower();
        const VecRealView &du = it.delta_upper();
        const VecRealView &zl = it.dual_bounds_l();
        const VecRealView &zu = it.dual_bounds_u();
        Scalar sum_aff = 0.;
        Index count = 0;
        if (lean_bookkeeping_)
        {
            for (const Index i : idx_lb_)
                sum_aff += (dl(i) + alpha_pr * ds_aff(i)) * (zl(i) + alpha_du * dzl_aff(i));
            for (const Index i : idx_ub_)
                sum_aff += (du(i) - alpha_pr * ds_aff(i)) * (zu(i) + alpha_du * dzu_aff(i));
            count = static_cast<Index>(idx_lb_.size() + idx_ub_.size());
            if (count == 0)
                return 0.;
            return sum_aff / static_cast<Scalar>(count);
        }
        for (Index i = 0; i < n; ++i)
        {
            if (lb[i])
            {
                const Scalar sl_new = dl(i) + alpha_pr * ds_aff(i);
                const Scalar zl_new = zl(i) + alpha_du * dzl_aff(i);
                sum_aff += sl_new * zl_new;
                count++;
            }
            if (ub[i])
            {
                const Scalar su_new = du(i) - alpha_pr * ds_aff(i);
                const Scalar zu_new = zu(i) + alpha_du * dzu_aff(i);
                sum_aff += su_new * zu_new;
                count++;
            }
        }
        if (count == 0)
            return 0.;
        return sum_aff / static_cast<Scalar>(count);
    }

    template <typename ProblemType>
    LinsolReturnFlag MehrotraQpAlgorithm<ProblemType>::compute_predictor_corrector_step(
        Scalar &alpha_pr_out, Scalar &alpha_du_out, Scalar &sigma_out)
    {
        IpIterate<ProblemType> &curr = ipdata_->current_iterate();
        const Scalar mu = std::max(curr.mu(), mu_min_);

        // -------- assemble linear system at the current iterate --------------
        // RHS for stationarity / feasibility blocks (identical for affine and corrector)
        if (fused_residuals_)
        {
            rhs_x_ = res_x_;
            rhs_s_ = res_s_;
            rhs_g_ = res_g_;
        }
        else
        {
            rhs_x_ = curr.dual_infeasibility_x();
            rhs_s_ = curr.dual_infeasibility_s();
            rhs_g_ = curr.constr_viol();
        }
        // Affine complementarity: target = 0  -> rhs = compl (no -mu shift)
        rhs_cl_ = curr.complementarity_l();
        rhs_cu_ = curr.complementarity_u();
        
        // Baseline: no inertia/dual regularization for a convex QP -- its
        // reduced Hessian is normally PD, so the one-shot factorization below
        // is the fast path. When reg_enabled_ is set, an INDEFINITE/
        // NOFULL_RANK pivot failure instead triggers a retry with growing
        // Hessian/dual regularization (same scheme as the NLP solver's
        // IpSearchDirImpl, see ip_search_dir.hxx) rather than aborting.
        // (lean bookkeeping: skipped, the first try of the loop below sets them anyway)
        if (!lean_bookkeeping_)
        {
            curr.set_Dx(curr.primal_damping());
            curr.set_De(VecRealScalar(curr.De().m(), 0.));
            curr.set_De_is_zero(true);
        }

        // Fast path: regularized equalities and no iterative refinement. The polish
        // iteration (see optimize) uses the exact elimination and refinement instead.
        const Scalar delta_c_base = polishing_ ? 0. : delta_c_eq_;
        pd_solver_->set_max_it_ref((it_ref_ || polishing_) ? max_it_ref_ : 0);

        Scalar delta_w = 0.;
        Scalar delta_c = delta_c_base;
        bool first_try_delta_w = true;
        Index indefinite_tries = 0;

        // -------- predictor: factorize + solve (retried under regularization) --
        LinsolReturnFlag ret_aff;
        for (Index try_ = 0;; ++try_)
        {
            // std::cout << "try: " << try_ << ", delta_w: " << delta_w << ", delta_c: " << delta_c
            //           << std::endl;
            curr.set_Dx(VecRealScalar(curr.Dx().m(), delta_w) + curr.primal_damping());
            curr.set_De(VecRealScalar(curr.De().m(), delta_c));
            curr.set_De_is_zero(delta_c == 0.);

            LinearSystem<PdSystemType<ProblemType>> ls(
                curr.info(), curr.jacobian(), curr.hessian(), curr.Dx(), curr.De_is_zero(),
                curr.De(), curr.delta_lower(), curr.delta_upper(), curr.dual_bounds_l(),
                curr.dual_bounds_u(), rhs_x_, rhs_s_, rhs_g_, rhs_cl_, rhs_cu_);

            {
                ScopedTimer _t(ipdata_->timing_statistics().compute_search_dir,
                               ipdata_->timing_statistics());
                ret_aff = pd_solver_->solve_in_place(ls);
            }

            bool solved;
            switch (ret_aff)
            {
            case LinsolReturnFlag::SUCCESS:
            case LinsolReturnFlag::ITREF_MAX_ITER:
            case LinsolReturnFlag::ITREF_INCREASE:
                solved = true;
                break;
            case LinsolReturnFlag::INDEFINITE:
            case LinsolReturnFlag::NOFULL_RANK:
                solved = false;
                break;
            default:
                return ret_aff;
            }
            if (solved)
                break;
            // Disabled (default): bail out exactly like the original
            // one-shot behavior.
            if (!reg_enabled_ || try_ >= reg_max_tries_ - 1)
                return ret_aff;

            if (ret_aff == LinsolReturnFlag::INDEFINITE)
            {
                ++indefinite_tries;
                // delta_w is injected before the per-stage equality nullspace
                // projection (aug_system_solver.cpp); on a shooting OCP that
                // projection is oblique and can absorb an arbitrarily large
                // delta_w without the factored block's pivots improving. So
                // delta_wmax_ caps delta_w growth, it does not gate whether we
                // keep retrying: once delta_w alone has had a few tries (or
                // would need to exceed delta_wmax_ to keep growing -- e.g.
                // because delta_w_last_ carried over a large value from a
                // previous outer iteration), engage delta_c instead. Nonzero
                // delta_c switches the recursion to the penalty-based
                // equality elimination, where regularization lands directly
                // on the factored diagonal rather than through that
                // projection.
                const Scalar next_delta_w =
                    first_try_delta_w
                        ? (delta_w_last_ == 0. ? delta_w0_
                                                : std::max(delta_w_last_ * kappa_wmin_, delta_wmin_))
                        : (delta_w_last_ == 0. ? kappa_wplusem_ * delta_w : kappa_wplus_ * delta_w);
                if (delta_c == delta_c_base &&
                    (indefinite_tries >= delta_w_tries_before_c_ || next_delta_w > delta_wmax_))
                {
                    delta_c = std::max(delta_c_base, delta_c_stripe_ * std::pow(mu, kappa_c_));
                    // Retry with delta_c alone: the delta_w tried so far did not fix the
                    // factorization, and keeping it would store it in delta_w_last_ on
                    // success, so the next iteration would start (and fail) from an even
                    // larger delta_w -- a ratchet that ends in steps that no longer reduce
                    // the dual infeasibility. If delta_c alone is not enough, delta_w
                    // escalates again from its first-try value, now on top of delta_c.
                    delta_w = 0.;
                    first_try_delta_w = true;
                }
                else
                {
                    delta_w = next_delta_w;
                    first_try_delta_w = false;
                }
            }
            else // NOFULL_RANK
            {
                delta_c = std::max(delta_c, delta_c_stripe_ * std::pow(mu, kappa_c_));
            }
        }
        if (delta_w > 0.)
            delta_w_last_ = delta_w;
        curr.search_dir_info().inertia_correction_primal = delta_w;
        curr.search_dir_info().inertia_correction_dual = delta_c;

        // Rebuild ls against the (possibly regularized) Dx/De that succeeded;
        // the corrector below reuses this cached factorization rather than
        // refactoring, so it must see the exact same Dx/De/De_is_zero.
        LinearSystem<PdSystemType<ProblemType>> ls(
            curr.info(), curr.jacobian(), curr.hessian(), curr.Dx(), curr.De_is_zero(),
            curr.De(), curr.delta_lower(), curr.delta_upper(), curr.dual_bounds_l(),
            curr.dual_bounds_u(), rhs_x_, rhs_s_, rhs_g_, rhs_cl_, rhs_cu_);

        // After solve_in_place, the rhs vectors hold the (affine) solution.
        // Stash the slices we need for the corrector RHS.
        ds_aff_ = rhs_s_;
        dzl_aff_ = rhs_cl_;
        dzu_aff_ = rhs_cu_;

        // -------- compute the Mehrotra centering parameter --------------------
        Scalar alpha_aff_pr, alpha_aff_du;
        if (lean_bookkeeping_)
            max_step_sizes(1.0, ds_aff_, dzl_aff_, dzu_aff_, alpha_aff_pr, alpha_aff_du);
        else
        {
            alpha_aff_pr = curr.maximum_step_size_primal(1.0, ds_aff_);
            alpha_aff_du = curr.maximum_step_size_dual(1.0, dzl_aff_, dzu_aff_);
        }
        const Scalar mu_aff =
            compute_mu_aff(alpha_aff_pr, alpha_aff_du, ds_aff_, dzl_aff_, dzu_aff_);

        Scalar sigma = 0.;
        if (mu > 0.)
            sigma = std::pow(mu_aff / mu, 3.);
        sigma = std::min(std::max(sigma, 0.), sigma_max_);
        const Scalar sigma_mu = sigma * mu;
        sigma_out = sigma;
        last_mu_aff_ = mu_aff;

        // -------- corrector: rebuild RHS, reuse factorization -----------------
        const auto &lb = curr.lower_bounded();
        const auto &ub = curr.upper_bounded();

        if (fused_residuals_)
        {
            rhs_x_ = res_x_;
            rhs_s_ = res_s_;
            rhs_g_ = res_g_;
        }
        else
        {
            rhs_x_ = curr.dual_infeasibility_x();
            rhs_s_ = curr.dual_infeasibility_s();
            rhs_g_ = curr.constr_viol();
        }
        rhs_cl_ = if_else(lb,
                          curr.complementarity_l() + ds_aff_ * dzl_aff_ -
                              VecRealScalar(ds_aff_.m(), sigma_mu),
                          VecRealScalar(rhs_cl_.m(), 0.));
        rhs_cu_ = if_else(ub,
                          curr.complementarity_u() - ds_aff_ * dzu_aff_ -
                              VecRealScalar(ds_aff_.m(), sigma_mu),
                          VecRealScalar(rhs_cu_.m(), 0.));

        LinsolReturnFlag ret_cor;
        {
            ScopedTimer _t(ipdata_->timing_statistics().compute_search_dir,
                           ipdata_->timing_statistics());
            ret_cor = pd_solver_->solve_in_place_rhs(ls);
        }
        switch (ret_cor)
        {
        case LinsolReturnFlag::SUCCESS:
        case LinsolReturnFlag::ITREF_MAX_ITER:
        case LinsolReturnFlag::ITREF_INCREASE:
            break;
        default:
            return ret_cor;
        }

        // Now rhs_* hold the corrector (full) direction. Store on iterate.
        curr.set_delta_primal_x(rhs_x_);
        curr.set_delta_primal_s(rhs_s_);
        curr.set_delta_dual_eq(rhs_g_);
        curr.set_delta_dual_bounds_l(rhs_cl_);
        curr.set_delta_dual_bounds_u(rhs_cu_);

        const Scalar tau = std::max(tau_min_, 1. - mu);
        if (lean_bookkeeping_)
            max_step_sizes(tau, rhs_s_, rhs_cl_, rhs_cu_, alpha_pr_out, alpha_du_out);
        else
        {
            alpha_pr_out = curr.maximum_step_size_primal(tau);
            alpha_du_out = curr.maximum_step_size_dual(tau);
        }
        return ret_cor;
    }

    template <typename ProblemType>
    void MehrotraQpAlgorithm<ProblemType>::apply_step(Scalar alpha_pr, Scalar alpha_du)
    {
        IpIterate<ProblemType> &curr = ipdata_->current_iterate();
        IpIterate<ProblemType> &trial = ipdata_->trial_iterate();

        // Primal x via NLP retraction (Euclidean by default, manifold-aware otherwise)
        trial.set_primal_x_from_step(curr.primal_x(), curr.delta_primal_x(), alpha_pr);
        trial.set_primal_s(curr.primal_s() + alpha_pr * curr.delta_primal_s());
        trial.set_dual_eq(curr.dual_eq() + alpha_du * curr.delta_dual_eq());
        trial.set_dual_bounds_l(curr.dual_bounds_l() + alpha_du * curr.delta_dual_bounds_l());
        trial.set_dual_bounds_u(curr.dual_bounds_u() + alpha_du * curr.delta_dual_bounds_u());
        trial.set_mu(curr.mu());

        // Step bookkeeping (for output)
        curr.step_info().alpha_primal = alpha_pr;
        curr.step_info().alpha_dual = alpha_du;
        // only used for output (lean bookkeeping: skipped unless verbose)
        if (!lean_bookkeeping_ || verbose_)
            curr.step_info().step_length =
                std::max({norm_inf(curr.delta_primal_x()), norm_inf(curr.delta_primal_s()),
                          norm_inf(curr.delta_dual_eq()), norm_inf(curr.delta_dual_bounds_l()),
                          norm_inf(curr.delta_dual_bounds_u())});

        ipdata_->accept_trial_iterate();
    }

    template <typename ProblemType>
    void MehrotraQpAlgorithm<ProblemType>::print_header() const
    {
        if (!verbose_)
            return;
        PRINT_ITERATIONS << std::setw(4) << "iter" << " " << std::setw(12) << "objective" << " "
                         << std::setw(9) << "inf_pr" << " " << std::setw(9) << "inf_du" << " "
                         << std::setw(9) << "inf_co" << " " << std::setw(9) << "mu" << " "
                         << std::setw(9) << "mu_aff" << " " << std::setw(7) << "sigma" << " "
                         << std::setw(9) << "alpha_pr" << " " << std::setw(9) << "alpha_du"
                         << std::endl;
    }

    template <typename ProblemType>
    void MehrotraQpAlgorithm<ProblemType>::print_iteration(
        Scalar inf_pr, Scalar inf_du, Scalar inf_compl, Scalar mu_aff, Scalar sigma,
        Scalar alpha_pr, Scalar alpha_du) const
    {
        if (!verbose_)
            return;
        IpIterate<ProblemType> &it =
            const_cast<IpData<ProblemType> *>(ipdata_.get())->current_iterate();
        PRINT_ITERATIONS << std::setw(4) << iteration_ << "  " << std::setw(12) << std::scientific
                         << std::setprecision(4) << it.obj_value() << " " << std::setw(9)
                         << std::scientific << std::setprecision(2) << inf_pr << " " << std::setw(9)
                         << std::scientific << std::setprecision(2) << inf_du << " " << std::setw(9)
                         << std::scientific << std::setprecision(2) << inf_compl << " "
                         << std::setw(9) << std::scientific << std::setprecision(2) << mu_ << " "
                         << std::setw(9) << std::scientific << std::setprecision(2) << mu_aff
                         << " " << std::setw(7) << std::fixed << std::setprecision(3) << sigma
                         << " " << std::setw(9) << std::scientific << std::setprecision(2)
                         << alpha_pr << " " << std::setw(9) << std::scientific
                         << std::setprecision(2) << alpha_du << std::endl;
    }

    template <typename ProblemType>
    IpSolverReturnFlag MehrotraQpAlgorithm<ProblemType>::optimize()
    {
        reset();
        ipdata_->timing_statistics().full_algorithm.start();

        {
            ScopedTimer _t(ipdata_->timing_statistics().initialization,
                           ipdata_->timing_statistics());
            initializer_->set_init_eq_mult(eq_mult_init_);
            pd_solver_->set_max_it_ref(it_ref_ ? max_it_ref_ : 0);
            initializer_->initialize();
        }
        if (!std::is_same<ProblemType, OcpType>::value)
            fused_residuals_ = false; // compute_residuals is implemented for OCPs only
        if (lean_bookkeeping_)
            build_bound_index_lists();
        if (fused_residuals_)
            compute_constant_terms();

        // Initial mu reflects current complementarity, so the very first
        // sigma = (mu_aff/mu)^3 is meaningful.
        recompute_mu();

        print_header();

        IpSolverReturnFlag ret = IpSolverReturnFlag::Unknown;
        while (true)
        {
            ipdata_->get_nlp()->callback(*ipdata_);

            Scalar inf_pr, inf_du;
            if (fused_residuals_)
            {
                compute_residuals();
                inf_pr = inf_pr_;
                inf_du = inf_du_;
            }
            else
            {
                inf_pr = norm_inf(ipdata_->current_iterate().constr_viol());
                inf_du = std::max(norm_inf(ipdata_->current_iterate().dual_infeasibility_x()),
                                  norm_inf(ipdata_->current_iterate().dual_infeasibility_s()));
            }
            // lean bookkeeping: computed by the last recompute_mu() on this iterate
            const Scalar inf_compl =
                lean_bookkeeping_
                    ? inf_compl_
                    : std::max(norm_inf(ipdata_->current_iterate().complementarity_l()),
                               norm_inf(ipdata_->current_iterate().complementarity_u()));

            // Convergence: KKT residuals all below tol (mu drives compl, the
            // other two come from constr_viol and dual_infeas).
            if (inf_pr <= constr_viol_tol_ && inf_du <= tol_ && inf_compl <= tol_)
            {
                // Accuracy safeguard: a step from the fast path (regularized
                // equalities, no refinement) can pass the test with a residual that
                // still moves the objective noticeably. Take one more iteration with
                // the exact elimination and refinement, then test again.
                const bool fast_path = delta_c_eq_ > 0. || !it_ref_;
                const Scalar polish_tol = polish_rel_tol_ * std::min(tol_, constr_viol_tol_);
                if (polish_ && fast_path && !polished_ && iteration_ < max_iter_ &&
                    std::max(inf_pr, inf_du) > polish_tol)
                {
                    polishing_ = true;
                    polished_ = true;
                }
                else
                {
                    if (verbose_)
                        print_iteration(inf_pr, inf_du, inf_compl, 0., 0., 0., 0.);
                    ret = IpSolverReturnFlag::Success;
                    break;
                }
            }
            if (iteration_ >= max_iter_)
            {
                if (verbose_)
                    print_iteration(inf_pr, inf_du, inf_compl, 0., 0., 0., 0.);
                ret = IpSolverReturnFlag::MaxIterExceeded;
                break;
            }

            Scalar alpha_pr = 0., alpha_du = 0., sigma = 0.;
            
            LinsolReturnFlag sd_ret =
                compute_predictor_corrector_step(alpha_pr, alpha_du, sigma);
            if (sd_ret == LinsolReturnFlag::UNKNOWN ||
                sd_ret == LinsolReturnFlag::NAN_SOLUTION ||
                sd_ret == LinsolReturnFlag::INDEFINITE ||
                sd_ret == LinsolReturnFlag::NOFULL_RANK)
            {
                if (polishing_)
                {
                    // The current iterate already passed the convergence test; a
                    // polish step that cannot be computed (e.g. rank-deficient
                    // equalities without inertia correction) must not turn it into
                    // a failure.
                    polishing_ = false;
                    if (verbose_)
                        print_iteration(inf_pr, inf_du, inf_compl, 0., 0., 0., 0.);
                    ret = IpSolverReturnFlag::Success;
                    break;
                }
                ret = IpSolverReturnFlag::ErrorInStepComputation;
                std::cout << "Error in step computation. linsol return flag is "; PrintSdReturnFlag(sd_ret);
                break;
            }

            print_iteration(inf_pr, inf_du, inf_compl, last_mu_aff_, sigma, alpha_pr, alpha_du);

            apply_step(alpha_pr, alpha_du);
            polishing_ = false;

            // Update mu from the new complementarity, then keep z away from
            // ill-conditioned values via the same kappa_sigma trick the NLP
            // solver uses. Cheap if the bounds are well-behaved.
            recompute_mu();
            ipdata_->current_iterate().modify_dual_bounds(std::max(mu_, mu_min_));
            recompute_mu();

            ++iteration_;
            ipdata_->set_iteration_number(iteration_);
        }

        ipdata_->timing_statistics().full_algorithm.pause();
        return ret;
    }

    template <typename ProblemType>
    void MehrotraQpAlgorithm<ProblemType>::register_options(OptionRegistry &registry)
    {
        registry.register_option("max_iter", &MehrotraQpAlgorithm<ProblemType>::set_max_iter, this);
        registry.register_option("tolerance", &MehrotraQpAlgorithm<ProblemType>::set_tolerance, this);
        registry.register_option("constr_viol_tol", &MehrotraQpAlgorithm<ProblemType>::set_constr_viol_tol, this);

        // Inertia correction (off by default -- see set_reg_enabled).
        registry.register_option("qp_reg_enabled", &MehrotraQpAlgorithm<ProblemType>::set_reg_enabled, this);
        registry.register_option("qp_delta_w0", &MehrotraQpAlgorithm<ProblemType>::set_delta_w0, this);
        registry.register_option("qp_delta_wmin", &MehrotraQpAlgorithm<ProblemType>::set_delta_wmin, this);
        registry.register_option("qp_delta_wmax", &MehrotraQpAlgorithm<ProblemType>::set_delta_wmax, this);
        registry.register_option("qp_kappa_wmin", &MehrotraQpAlgorithm<ProblemType>::set_kappa_wmin, this);
        registry.register_option("qp_kappa_wplus", &MehrotraQpAlgorithm<ProblemType>::set_kappa_wplus, this);
        registry.register_option("qp_kappa_wplusem", &MehrotraQpAlgorithm<ProblemType>::set_kappa_wplusem, this);
        registry.register_option("qp_kappa_c", &MehrotraQpAlgorithm<ProblemType>::set_kappa_c, this);
        registry.register_option("qp_delta_c_stripe", &MehrotraQpAlgorithm<ProblemType>::set_delta_c_stripe, this);
        registry.register_option("qp_reg_max_tries", &MehrotraQpAlgorithm<ProblemType>::set_reg_max_tries, this);
        registry.register_option("qp_delta_w_tries_before_c", &MehrotraQpAlgorithm<ProblemType>::set_delta_w_tries_before_c, this);

        // Fast path and accuracy safeguard (see set_delta_c_eq and below).
        registry.register_option("qp_delta_c_eq", &MehrotraQpAlgorithm<ProblemType>::set_delta_c_eq, this);
        registry.register_option("qp_it_ref", &MehrotraQpAlgorithm<ProblemType>::set_it_ref, this);
        registry.register_option("qp_max_it_ref", &MehrotraQpAlgorithm<ProblemType>::set_max_it_ref, this);
        registry.register_option("qp_eq_mult_init", &MehrotraQpAlgorithm<ProblemType>::set_eq_mult_init, this);
        registry.register_option("qp_polish", &MehrotraQpAlgorithm<ProblemType>::set_polish, this);
        registry.register_option("qp_polish_rel_tol", &MehrotraQpAlgorithm<ProblemType>::set_polish_rel_tol, this);

        // QP-only implementation options (see set_lean_bookkeeping and below).
        registry.register_option("qp_lean_bookkeeping", &MehrotraQpAlgorithm<ProblemType>::set_lean_bookkeeping, this);
        registry.register_option("qp_fused_residuals", &MehrotraQpAlgorithm<ProblemType>::set_fused_residuals, this);
        registry.register_option("qp_check_residuals", &MehrotraQpAlgorithm<ProblemType>::set_check_residuals, this);
    }

    // ---------------------------------------------------------------------------
    // MehrotraQpBuilder
    // ---------------------------------------------------------------------------

    template <typename ProblemType>
    MehrotraQpBuilder<ProblemType>::MehrotraQpBuilder(const std::shared_ptr<Nlp<ProblemType>> &nlp)
    {
        nlp_orig_ = std::make_shared<IpNlpOrig<ProblemType>>(nlp);
    }

    template <typename ProblemType>
    std::shared_ptr<MehrotraQpAlgorithm<ProblemType>> MehrotraQpBuilder<ProblemType>::build()
    {
        // IpData manages the iterates (current/trial), the ProblemInfo, and
        // owns the bounds + Hessian/Jacobian storage. Same wiring as the NLP
        // builder, minus the components we are replacing (search dir, line
        // search, mu update, convergence check, iteration output, restoration).
        ipdata_ = std::make_shared<IpData<ProblemType>>(nlp_orig_);
        if (options_registry_)
            ipdata_->register_options(*options_registry_);

        const auto &ocp_dims = nlp_orig_->problem_dims();
        problem_info_ = std::make_shared<ProblemInfo<ProblemType>>(ocp_dims);
        aug_system_solver_ = std::make_shared<AugSystemSolver<ProblemType>>(*problem_info_);
        if (options_registry_)
            aug_system_solver_->register_options(*options_registry_);
        pd_solver_ =
            std::make_shared<PdSolverOrig<ProblemType>>(*problem_info_, aug_system_solver_);

        eq_mult_initializer_ =
            std::make_shared<IpEqMultInitializer<ProblemType>>(ipdata_, pd_solver_);
        if (options_registry_)
            options_registry_->register_options(*eq_mult_initializer_);

        initializer_ =
            std::make_shared<IpInitializer<ProblemType>>(ipdata_, eq_mult_initializer_);
        // The Mehrotra iteration has no line search or merit function to recover from a
        // poor start, and with the NLP defaults (1e-2) slacks start almost on their bounds:
        // the first affine steps are then cut to ~1e-4 and mu can diverge. Start further
        // inside; the options below still override these defaults.
        initializer_->set_bound_push(1e-1);
        initializer_->set_bound_frac(1e-1);
        if (options_registry_)
            options_registry_->register_options(*initializer_);

        nlp_orig_->set_timing_statistics(&ipdata_->timing_statistics());
        if (options_registry_)
            options_registry_->register_options(*nlp_orig_);

        algorithm_ = std::make_shared<MehrotraQpAlgorithm<ProblemType>>(
            ipdata_, nlp_orig_, pd_solver_, initializer_, eq_mult_initializer_);

        if (options_registry_)
        {
            options_registry_->register_option<Index>(
                "print_level", &PrintLevelManager::set_print_level);
            options_registry_->register_options(*algorithm_);
        }
        return algorithm_;
    }

} // namespace fatrop

#endif // __fatrop_fatrop_qp_hxx__
