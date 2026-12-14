//! Read material properties
template <unsigned Tdim>
mpm::GreenLagrangeHyperElastic<Tdim>::GreenLagrangeHyperElastic(
    unsigned id, const Json& material_properties)
    : Material<Tdim>(id, material_properties) {
  try {
    density_ = material_properties.at("density").template get<double>();
    youngs_modulus_ =
        material_properties.at("youngs_modulus").template get<double>();
    poisson_ratio_ =
        material_properties.at("poisson_ratio").template get<double>();

    // Calculate Lame's constants
    mu_ = youngs_modulus_ / (2.0 * (1. + poisson_ratio_));
    lambda_ = youngs_modulus_ * poisson_ratio_ /
              ((1. + poisson_ratio_) * (1. - 2. * poisson_ratio_));

    properties_ = material_properties;

    // Set elastic tensor
    this->compute_elastic_tensor_mandel();

  } catch (Json::exception& except) {
    console_->error("Material parameter not set: {} {}\n", except.what(),
                    except.id);
  }
}

//! Return elastic tensor (formatted for Mandel operation)
template <unsigned Tdim>
bool mpm::GreenLagrangeHyperElastic<Tdim>::compute_elastic_tensor_mandel() {
  const double a1 = lambda_ + 2. * mu_;
  const double a2 = lambda_;

  // clang-format off
  // compute elasticityTensor
  de_ = Eigen::Matrix<double, 6, 6>::Zero();
  de_(0,0)=a1;    de_(0,1)=a2;    de_(0,2)=a2;
  de_(1,0)=a2;    de_(1,1)=a1;    de_(1,2)=a2;
  de_(2,0)=a2;    de_(2,1)=a2;    de_(2,2)=a1;
  de_(3,3)=2*mu_;   de_(4,4)=2*mu_;   de_(5,5)=2*mu_;
  // clang-format on
  return true;
}

//! Construct Mandel push-forward operator from deformation gradient
template <unsigned Tdim>
typename mpm::GreenLagrangeHyperElastic<Tdim>::Matrix6x6
    mpm::GreenLagrangeHyperElastic<Tdim>::mandel_push_forward_operator(
        const Eigen::Matrix<double, 3, 3>& matrix_tensor) {

  // clang-format off
  // Deformation gradient components
  const double a = matrix_tensor(0, 0); const double b = matrix_tensor(0, 1); const double c = matrix_tensor(0, 2);
  const double d = matrix_tensor(1, 0); const double e = matrix_tensor(1, 1); const double f = matrix_tensor(1, 2);
  const double g = matrix_tensor(2, 0); const double h = matrix_tensor(2, 1); const double i = matrix_tensor(2, 2);

  const double sqrt2 = std::sqrt(2.0);

  Eigen::Matrix<double, 6, 6> mandel_push_forward_tensor =
      Eigen::Matrix<double, 6, 6>::Zero();

  // Normal components: 11, 22, 33
  mandel_push_forward_tensor(0,0) = a*a; mandel_push_forward_tensor(0,1) = b*b; mandel_push_forward_tensor(0,2) = c*c;
  mandel_push_forward_tensor(0,3) = sqrt2*a*b; mandel_push_forward_tensor(0,4) = sqrt2*b*c; mandel_push_forward_tensor(0,5) = sqrt2*a*c;

  mandel_push_forward_tensor(1,0) = d*d; mandel_push_forward_tensor(1,1) = e*e; mandel_push_forward_tensor(1,2) = f*f;
  mandel_push_forward_tensor(1,3) = sqrt2*d*e; mandel_push_forward_tensor(1,4) = sqrt2*e*f; mandel_push_forward_tensor(1,5) = sqrt2*d*f;

  mandel_push_forward_tensor(2,0) = g*g; mandel_push_forward_tensor(2,1) = h*h; mandel_push_forward_tensor(2,2) = i*i;
  mandel_push_forward_tensor(2,3) = sqrt2*g*h; mandel_push_forward_tensor(2,4) = sqrt2*h*i; mandel_push_forward_tensor(2,5) = sqrt2*g*i;

  // Shear component: 12
  mandel_push_forward_tensor(3,0) = sqrt2*a*d; mandel_push_forward_tensor(3,1) = sqrt2*b*e; mandel_push_forward_tensor(3,2) = sqrt2*c*f;
  mandel_push_forward_tensor(3,3) = a*e+b*d;  mandel_push_forward_tensor(3,4) = b*f+c*e; mandel_push_forward_tensor(3,5) = a*f+c*d;

  // Shear component: 23
  mandel_push_forward_tensor(4,0) = sqrt2*d*g; mandel_push_forward_tensor(4,1) = sqrt2*e*h; mandel_push_forward_tensor(4,2) = sqrt2*f*i;
  mandel_push_forward_tensor(4,3) = d*h+e*g;  mandel_push_forward_tensor(4,4) = e*i+f*h; mandel_push_forward_tensor(4,5) = d*i+f*g;

  // Shear component: 13
  mandel_push_forward_tensor(5,0) = sqrt2*a*g; mandel_push_forward_tensor(5,1) = sqrt2*b*h; mandel_push_forward_tensor(5,2) = sqrt2*c*i;
  mandel_push_forward_tensor(5,3) = a*h+b*g;  mandel_push_forward_tensor(5,4) = b*i+c*h; mandel_push_forward_tensor(5,5) = a*i+c*g;
  // clang-format on

  return mandel_push_forward_tensor;
}

//! Compute stress
template <unsigned Tdim>
Eigen::Matrix<double, 6, 1>
    mpm::GreenLagrangeHyperElastic<Tdim>::compute_stress(
        const Vector6d& stress,
        const Eigen::Matrix<double, 3, 3>& deformation_gradient,
        const Eigen::Matrix<double, 3, 3>& deformation_gradient_increment,
        const ParticleBase<Tdim>* ptr, mpm::dense_map* state_vars, double dt) {

  // Updated deformation gradient
  const Eigen::Matrix<double, 3, 3> updated_deformation_gradient =
      deformation_gradient_increment * deformation_gradient;
  const double updated_jacobian = updated_deformation_gradient.determinant();

  // Right Cauchy-Green strain
  const Eigen::Matrix<double, 3, 3> right_cauchy_green_tensor =
      updated_deformation_gradient.transpose() * updated_deformation_gradient;

  // Green Lagrange strain
  const Eigen::Matrix<double, 3, 3> green_lagrange_strain =
      0.5 *
      (right_cauchy_green_tensor - Eigen::Matrix<double, 3, 3>::Identity());

  // Green Lagrange strain vector in Mandel notation
  const Eigen::Matrix<double, 6, 1> green_lagrange_strain_vector =
      mpm::math::voigt_form(green_lagrange_strain, std::sqrt(2.0));

  // PK2 stress in Mandel notation
  const Eigen::Matrix<double, 6, 1> pk2_stress_mandel_vector =
      de_ * green_lagrange_strain_vector;

  // Compute updated deformation gradient Mandel transformation operator
  const Eigen::Matrix<double, 6, 6> updated_deformation_gradient_mandel =
      this->mandel_push_forward_operator(updated_deformation_gradient);

  // Kirchoff stress in Mandel notation
  const Eigen::Matrix<double, 6, 1> kirchhoff_stress_mandel_vector =
      updated_deformation_gradient_mandel * pk2_stress_mandel_vector;

  // Cauchy stress in Mandel notation
  Eigen::Matrix<double, 6, 1> cauchy_stress_mandel_vector;
  cauchy_stress_mandel_vector =
      kirchhoff_stress_mandel_vector / updated_jacobian;

  // Cauchy stress in Voigt notation
  Eigen::Matrix<double, 6, 1> cauchy_stress_vector =
      cauchy_stress_mandel_vector;
  cauchy_stress_vector.tail<3>() /= std::sqrt(2.0);

  return cauchy_stress_vector;
}

//! Compute consistent tangent matrix
template <unsigned Tdim>
Eigen::Matrix<double, 6, 6>
    mpm::GreenLagrangeHyperElastic<Tdim>::compute_consistent_tangent_matrix(
        const Vector6d& stress, const Vector6d& prev_stress,
        const Eigen::Matrix<double, 3, 3>& deformation_gradient,
        const Eigen::Matrix<double, 3, 3>& deformation_gradient_increment,
        const ParticleBase<Tdim>* ptr, mpm::dense_map* state_vars, double dt,
        double lin_v, double lin_a) {

  // Updated deformation gradient
  const Eigen::Matrix<double, 3, 3> updated_deformation_gradient =
      deformation_gradient_increment * deformation_gradient;
  const double updated_jacobian = updated_deformation_gradient.determinant();

  // Right Cauchy-Green strain
  const Eigen::Matrix<double, 3, 3> right_cauchy_green_tensor =
      updated_deformation_gradient.transpose() * updated_deformation_gradient;

  // Compute updated deformation gradient Mandel transformation operator
  const Eigen::Matrix<double, 6, 6> updated_deformation_gradient_mandel =
      this->mandel_push_forward_operator(updated_deformation_gradient);

  // Compute consistent tangent matrix in Mandel notation
  const Eigen::Matrix<double, 6, 6> consistent_tangent_mandel =
      updated_deformation_gradient_mandel * de_ *
      updated_deformation_gradient_mandel.transpose() / updated_jacobian;

  // Convert consistent tangent matrix to Voigt notation
  Eigen::Matrix<double, 6, 6> const_tangent = consistent_tangent_mandel;
  // Scale shear stress components (rows)
  const_tangent.bottomRows<3>() /= std::sqrt(2.0);

  // Scale engineering shear strain components (columns)
  const_tangent.rightCols<3>() /= std::sqrt(2.0);

  return const_tangent;
}