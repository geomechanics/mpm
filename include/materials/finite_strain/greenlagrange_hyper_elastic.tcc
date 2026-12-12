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
    this->compute_elastic_tensor();

  } catch (Json::exception& except) {
    console_->error("Material parameter not set: {} {}\n", except.what(),
                    except.id);
  }
}

//! Return elastic tensor (formatted for Mandel operation)
template <unsigned Tdim>
bool mpm::GreenLagrangeHyperElastic<Tdim>::compute_elastic_tensor() {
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

//! Compute stress
template <unsigned Tdim>
Eigen::Matrix<double, 6, 1> mpm::GreenLagrangeHyperElastic<Tdim>::compute_stress(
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
      0.5 * (right_cauchy_green_tensor - Eigen::Matrix<double, 3, 3>::Identity());

  // Green Lagrange strain vector in Mandel notation
  const Eigen::Matrix<double, 6, 1> green_lagrange_strain_vector =
      mpm::math::voigt_form(green_lagrange_strain, std::sqrt(2.0));

  // PK2 stress in Mandel notation
  const Eigen::Matrix<double, 6, 1> pk2_stress_mandel_vector =
      de_ * green_lagrange_strain_vector;

  // Compute updated deformation gradient Mandel transformation operator
  const Eigen::Matrix<double, 6, 6> updated_deformation_gradient_mandel =
      mpm::math::deformation_gradient_mandel_convert(updated_deformation_gradient);

  // Kirchoff stress in Mandel notation
  const Eigen::Matrix<double, 6, 1> kirchhoff_stress_mandel_vector =
      updated_deformation_gradient_mandel * pk2_stress_mandel_vector;

  // Cauchy stress in Mandel notation
  Eigen::Matrix<double, 6, 1> cauchy_stress_mandel_vector;
      cauchy_stress_mandel_vector = kirchhoff_stress_mandel_vector / updated_jacobian;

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
      mpm::math::deformation_gradient_mandel_convert(updated_deformation_gradient);

  // Compute consistent tangent matrix in Mandel notation
  const Eigen::Matrix<double, 6, 6> consistent_tangent_mandel =
      updated_deformation_gradient_mandel * de_ *
      updated_deformation_gradient_mandel.transpose() / updated_jacobian;

  // Convert consistent tangent matrix to Voigt notation by scaling shear components
  Eigen::Matrix<double, 6, 6> const_tangent =
      consistent_tangent_mandel;
      // Scale shear stress components (rows)
      const_tangent.bottomRows<3>() /= std::sqrt(2.0);

      // Scale engineering shear strain components (columns)
      const_tangent.rightCols<3>() /= std::sqrt(2.0);

  return const_tangent;
}