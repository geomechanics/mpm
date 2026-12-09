#ifndef MPM_MATERIAL_HENCKY_HYPER_ELASTO_PLASTIC_H_
#define MPM_MATERIAL_HENCKY_HYPER_ELASTO_PLASTIC_H_

#include <limits>

#include "Eigen/Dense"

#include "material.h"
#include "math_utility.h"

#include <iostream>

namespace mpm {

//! HenckyHyperElastoPlastic class
//! \brief Hencky Hyper Elasto Plastic material model
//! \details HenckyHyperElastoPlastic class stresses and strains
//! \tparam Tdim Dimension
template <unsigned Tdim>
class HenckyHyperElastoPlastic : public Material<Tdim> {
 public:
  //! Define a vector of 6 dof
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  //! Define a Matrix of 6 x 6
  using Matrix6x6 = Eigen::Matrix<double, 6, 6>;

  //! Constructor with id
  //! \param[in] material_properties Material properties
  HenckyHyperElastoPlastic(unsigned id, const Json& material_properties);

  //! Destructor
  ~HenckyHyperElastoPlastic() override {};

  //! Delete copy constructor
  HenckyHyperElastoPlastic(const HenckyHyperElastoPlastic&) = delete;

  //! Delete assignement operator
  HenckyHyperElastoPlastic& operator=(const HenckyHyperElastoPlastic&) = delete;

  //! Initialise history variables
  //! \retval state_vars State variables with history
  mpm::dense_map initialise_state_variables() override {
    mpm::dense_map state_vars;
    // Committed elastic left Cauchy-Green tensor (initialised to I)
    state_vars["be_xx"] = 1.0;
    state_vars["be_yy"] = 1.0;
    state_vars["be_zz"] = 1.0;
    state_vars["be_xy"] = 0.0;
    state_vars["be_yz"] = 0.0;
    state_vars["be_zx"] = 0.0;
    // Trial elastic left Cauchy-Green tensor for consistent linearization
    state_vars["be_trial_xx"] = 1.0;
    state_vars["be_trial_yy"] = 1.0;
    state_vars["be_trial_zz"] = 1.0;
    state_vars["be_trial_xy"] = 0.0;
    state_vars["be_trial_yz"] = 0.0;
    state_vars["be_trial_zx"] = 0.0;
    state_vars["pc"] = pc0_;
    state_vars["yield_state"] = 0.0;
    state_vars["plastic_volumetric_strain"] = 0.0;
    // Cached converged return-mapping quantities for algorithmic tangent
    state_vars["ev"] = 0.0;
    state_vars["es"] = 0.0;
    state_vars["dphi"] = 0.0;
    // Guard so initial stress -> b_e^0 inversion runs at most once
    state_vars["be_initialised"] = 0.0;
    return state_vars;
  }

  //! State variables
  std::vector<std::string> state_variables() const override {
    return {"be_xx",
            "be_yy",
            "be_zz",
            "be_xy",
            "be_yz",
            "be_zx",
            "be_trial_xx",
            "be_trial_yy",
            "be_trial_zz",
            "be_trial_xy",
            "be_trial_yz",
            "be_trial_zx",
            "pc",
            "yield_state",
            "plastic_volumetric_strain",
            "ev",
            "es",
            "dphi",
            "be_initialised"};
  }

  //! Reset per-step trial indicators at the start of a time step
  //! \param[in,out] state_vars History-dependent state variables
  void initialise(mpm::dense_map* state_vars) override {
    (*state_vars)["yield_state"] = 0.0;
    (*state_vars)["dphi"] = 0.0;
    (*state_vars)["be_trial_xx"] = state_vars->at("be_xx");
    (*state_vars)["be_trial_yy"] = state_vars->at("be_yy");
    (*state_vars)["be_trial_zz"] = state_vars->at("be_zz");
    (*state_vars)["be_trial_xy"] = state_vars->at("be_xy");
    (*state_vars)["be_trial_yz"] = state_vars->at("be_yz");
    (*state_vars)["be_trial_zx"] = state_vars->at("be_zx");
  }

  //! Compute stress
  //! \param[in] stress Stress
  //! \param[in] deformation_gradient Deformation gradient at the current step
  //! \param[in] deformation_gradient_increment Deformation gradient increment
  //! \param[in] particle Constant point to particle base
  //! \param[in] state_vars History-dependent state variables
  //! \param[in] dt Time step increment
  //! \retval updated_stress Updated value of stress
  Vector6d compute_stress(
      const Vector6d& stress,
      const Eigen::Matrix<double, 3, 3>& deformation_gradient,
      const Eigen::Matrix<double, 3, 3>& deformation_gradient_increment,
      const ParticleBase<Tdim>* ptr, mpm::dense_map* state_vars,
      double dt) override;

  //! Compute consistent tangent matrix
  //! \param[in] stress Updated stress
  //! \param[in] prev_stress Stress at the current step
  //! \param[in] deformation_gradient Deformation gradient at the current step
  //! \param[in] deformation_gradient_increment Deformation gradient increment
  //! \param[in] particle Constant point to particle base
  //! \param[in] state_vars History-dependent state variables
  //! \param[in] dt Time step increment
  //! \param[in] lin_v Scheme dependent kinematic linearization parameter -
  //! velocity
  //! \param[in] lin_a Scheme dependent kinematic linearization parameter -
  //! acceleration
  //! \retval dmatrix Constitutive relations mattrix
  Matrix6x6 compute_consistent_tangent_matrix(
      const Vector6d& stress, const Vector6d& prev_stress,
      const Eigen::Matrix<double, 3, 3>& deformation_gradient,
      const Eigen::Matrix<double, 3, 3>& deformation_gradient_increment,
      const ParticleBase<Tdim>* ptr, mpm::dense_map* state_vars, double dt,
      double lin_v = 0.0, double lin_a = 0.0) override;

 protected:
  //! material id
  using Material<Tdim>::id_;
  //! Material properties
  using Material<Tdim>::properties_;
  //! Logger
  using Material<Tdim>::console_;

 private:
  //! Compute elastic tensor
  bool compute_elastic_tensor();

  //! Read symmetric 3x3 tensor from state_vars under given key prefix
  static Eigen::Matrix3d read_sym_tensor(const mpm::dense_map* state_vars,
                                         const std::string& prefix);

  //! Write symmetric 3x3 tensor to state_vars under given key prefix
  static void write_sym_tensor(const Eigen::Matrix3d& tensor,
                               const std::string& prefix,
                               mpm::dense_map* state_vars);

  //! Invert non-zero initial Cauchy stress into initial elastic b_e^0 once
  void initialise_elastic_state_from_stress(
      const Vector6d& initial_stress,
      const Eigen::Matrix3d& deformation_gradient,
      mpm::dense_map* state_vars) const;

  //! Build 3x3 MCC return-mapping Jacobian and trial-strain derivative
  void compute_local_mcc_derivatives(double ev, double es, double dphi,
                                     double pc, double bulk_modulus,
                                     double theta, double yield_scale,
                                     Eigen::Matrix3d* jacobian,
                                     Eigen::Matrix<double, 3, 2>* dr_dtrial)
      const;

 private:
  //! Elastic stiffness matrix
  Matrix6x6 de_;
  //! Initial Kirchhoff preconsolidation pressure (compression positive)
  double pc0_{std::numeric_limits<double>::max()};
  //! Critical state slope
  double m_{std::numeric_limits<double>::max()};
  //! Finite-strain bilogarithmic compression and swelling indices
  double lambda_hat_{std::numeric_limits<double>::max()};
  double kappa_hat_{std::numeric_limits<double>::max()};
  //! Density
  double density_{std::numeric_limits<double>::max()};
  //! Youngs modulus
  double youngs_modulus_{std::numeric_limits<double>::max()};
  //! Poisson ratio
  double poisson_ratio_{std::numeric_limits<double>::max()};
  //! mu of Lame's constants
  double mu_{std::numeric_limits<double>::max()};
  //! lambda of Lame's constants
  double lambda_{std::numeric_limits<double>::max()};
};  // HenckyHyperElastoPlastic class
}  // namespace mpm

#include "hencky_hyper_elasto_plastic.tcc"

#endif  // MPM_MATERIAL_HENCKY_HYPER_ELASTO_PLASTIC_H_