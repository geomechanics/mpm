#ifndef MPM_MATERIAL_GREEN_LAGRANGE_HYPERELASTIC_H_
#define MPM_MATERIAL_GREEN_LAGRANGE_HYPERELASTIC_H_

#include <limits>

#include "Eigen/Dense"

#include "material.h"
#include "math_utility.h"

namespace mpm {

//! GreenLagrangeHyperElastic class
//! \brief Saint Venant-Kirchhoff hyperelastic material model
//! \details Computes Green-Lagrange strain from the total deformation
//! gradient and evaluates second Piola-Kirchhoff stress using the
//! Saint Venant-Kirchhoff strain energy function.
//! Stress is pushed forward to Cauchy stress, while the material
//! elasticity tensor is transformed into the spatial Truesdell
//! constitutive tangent for implicit updated-Lagrangian assembly.
//! \tparam Tdim Dimension
template <unsigned Tdim>
class GreenLagrangeHyperElastic : public Material<Tdim> {
 public:
  //! Define a vector of 6 dof
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  //! Define a Matrix of 6 x 6
  using Matrix6x6 = Eigen::Matrix<double, 6, 6>;

  //! Constructor with id
  //! \param[in] material_properties Material properties
  GreenLagrangeHyperElastic(unsigned id, const Json& material_properties);

  //! Destructor
  ~GreenLagrangeHyperElastic() override {};

  //! Delete copy constructor
  GreenLagrangeHyperElastic(const GreenLagrangeHyperElastic&) = delete;

  //! Delete assignment operator
  GreenLagrangeHyperElastic& operator=(const GreenLagrangeHyperElastic&) =
      delete;

  //! Initialise history variables
  //! \retval state_vars State variables with history
  mpm::dense_map initialise_state_variables() override {
    mpm::dense_map state_vars;
    return state_vars;
  }

  //! State variables
  std::vector<std::string> state_variables() const override { return {}; }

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
  //! \retval dmatrix Spatial Truesdell constitutive tangent in Voigt notation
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
  bool compute_elastic_tensor_mandel();

 private:
  //! Construct 6x6 Mandel push-forward operator from deformation gradient
  static Matrix6x6 mandel_push_forward_operator(
      const Eigen::Matrix<double, 3, 3>& deformation_gradient);

 private:
  //! Elastic stiffness matrix
  Matrix6x6 de_;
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
};  // GreenLagrangeHyperElastic class
}  // namespace mpm

#include "green_lagrange_hyperelastic.tcc"

#endif  // MPM_MATERIAL_GREEN_LAGRANGE_HYPERELASTIC_H