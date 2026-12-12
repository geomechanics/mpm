//! Convert 2nd-order symmetric tensor from voigt notation to full matrix form
template <>
inline const Eigen::Matrix<double, 1, 1> mpm::math::matrix_form<1>(
    const Eigen::Matrix<double, 6, 1>& voigt_tensor, double shear_multiplier) {
  Eigen::Matrix<double, 1, 1> matrix_tensor;
  matrix_tensor(0, 0) = voigt_tensor(0);
  return matrix_tensor;
}

//! Convert 2nd-order symmetric tensor from voigt notation to full matrix form
template <>
inline const Eigen::Matrix<double, 2, 2> mpm::math::matrix_form<2>(
    const Eigen::Matrix<double, 6, 1>& voigt_tensor, double shear_multiplier) {
  Eigen::Matrix<double, 2, 2> matrix_tensor;
  matrix_tensor(0, 0) = voigt_tensor(0);
  matrix_tensor(1, 1) = voigt_tensor(1);

  matrix_tensor(0, 1) = shear_multiplier * voigt_tensor(3);
  matrix_tensor(1, 0) = matrix_tensor(0, 1);
  return matrix_tensor;
}

//! Convert 2nd-order symmetric tensor from voigt notation to full matrix form
template <>
inline const Eigen::Matrix<double, 3, 3> mpm::math::matrix_form<3>(
    const Eigen::Matrix<double, 6, 1>& voigt_tensor, double shear_multiplier) {
  return mpm::math::matrix_form(voigt_tensor, shear_multiplier);
}

//! Convert 2nd-order symmetric tensor from voigt notation to full matrix form
inline const Eigen::Matrix<double, 3, 3> mpm::math::matrix_form(
    const Eigen::Matrix<double, 6, 1>& voigt_tensor, double shear_multiplier) {
  Eigen::Matrix<double, 3, 3> matrix_tensor;
  matrix_tensor(0, 0) = voigt_tensor(0);
  matrix_tensor(1, 1) = voigt_tensor(1);
  matrix_tensor(2, 2) = voigt_tensor(2);

  matrix_tensor(0, 1) = shear_multiplier * voigt_tensor(3);
  matrix_tensor(1, 0) = matrix_tensor(0, 1);
  matrix_tensor(1, 2) = shear_multiplier * voigt_tensor(4);
  matrix_tensor(2, 1) = matrix_tensor(1, 2);
  matrix_tensor(0, 2) = shear_multiplier * voigt_tensor(5);
  matrix_tensor(2, 0) = matrix_tensor(0, 2);

  return matrix_tensor;
}

//! Convert 2nd-order symmetric tensor from full matrix form to voigt notation
template <>
inline const Eigen::Matrix<double, 6, 1> mpm::math::voigt_form<1>(
    const Eigen::Matrix<double, 1, 1>& matrix_tensor, double shear_multiplier) {
  Eigen::Matrix<double, 6, 1> voigt_tensor =
      Eigen::Matrix<double, 6, 1>::Zero();
  voigt_tensor(0) = matrix_tensor(0, 0);
  return voigt_tensor;
}

//! Convert 2nd-order symmetric tensor from full matrix form to voigt notation
template <>
inline const Eigen::Matrix<double, 6, 1> mpm::math::voigt_form<2>(
    const Eigen::Matrix<double, 2, 2>& matrix_tensor, double shear_multiplier) {
  Eigen::Matrix<double, 6, 1> voigt_tensor =
      Eigen::Matrix<double, 6, 1>::Zero();
  voigt_tensor(0) = matrix_tensor(0, 0);
  voigt_tensor(1) = matrix_tensor(1, 1);

  voigt_tensor(3) = shear_multiplier * matrix_tensor(0, 1);
  return voigt_tensor;
}

//! Convert 2nd-order symmetric tensor from full matrix form to voigt notation
template <>
inline const Eigen::Matrix<double, 6, 1> mpm::math::voigt_form<3>(
    const Eigen::Matrix<double, 3, 3>& matrix_tensor, double shear_multiplier) {
  return mpm::math::voigt_form(matrix_tensor, shear_multiplier);
}

//! Convert 2nd-order symmetric tensor from full matrix form to voigt notation
inline const Eigen::Matrix<double, 6, 1> mpm::math::voigt_form(
    const Eigen::Matrix<double, 3, 3>& matrix_tensor, double shear_multiplier) {
  Eigen::Matrix<double, 6, 1> voigt_tensor;
  voigt_tensor(0) = matrix_tensor(0, 0);
  voigt_tensor(1) = matrix_tensor(1, 1);
  voigt_tensor(2) = matrix_tensor(2, 2);
  voigt_tensor(3) = shear_multiplier * matrix_tensor(0, 1);
  voigt_tensor(4) = shear_multiplier * matrix_tensor(1, 2);
  voigt_tensor(5) = shear_multiplier * matrix_tensor(0, 2);
  return voigt_tensor;
}


 //! Convert deformation gradient into 6x6 Mandel transformation operator
inline const Eigen::Matrix<double, 6, 6>
mpm::math::deformation_gradient_mandel_convert(
    const Eigen::Matrix<double, 3, 3>& matrix_tensor) {

  // clang-format off
  // Deformation gradient components
  const double a = matrix_tensor(0, 0); const double b = matrix_tensor(0, 1); const double c = matrix_tensor(0, 2);
  const double d = matrix_tensor(1, 0); const double e = matrix_tensor(1, 1); const double f = matrix_tensor(1, 2);
  const double g = matrix_tensor(2, 0); const double h = matrix_tensor(2, 1); const double i = matrix_tensor(2, 2);

  const double sqrt2 = std::sqrt(2.0);

  Eigen::Matrix<double, 6, 6> deformation_gradient_mandel_tensor =
      Eigen::Matrix<double, 6, 6>::Zero();

  // Normal components: 11, 22, 33
  deformation_gradient_mandel_tensor(0,0) = a*a; deformation_gradient_mandel_tensor(0,1) = b*b; deformation_gradient_mandel_tensor(0,2) = c*c;
  deformation_gradient_mandel_tensor(0,3) = sqrt2*a*b; deformation_gradient_mandel_tensor(0,4) = sqrt2*b*c; deformation_gradient_mandel_tensor(0,5) = sqrt2*a*c;

  deformation_gradient_mandel_tensor(1,0) = d*d; deformation_gradient_mandel_tensor(1,1) = e*e; deformation_gradient_mandel_tensor(1,2) = f*f;
  deformation_gradient_mandel_tensor(1,3) = sqrt2*d*e; deformation_gradient_mandel_tensor(1,4) = sqrt2*e*f; deformation_gradient_mandel_tensor(1,5) = sqrt2*d*f;

  deformation_gradient_mandel_tensor(2,0) = g*g; deformation_gradient_mandel_tensor(2,1) = h*h; deformation_gradient_mandel_tensor(2,2) = i*i;
  deformation_gradient_mandel_tensor(2,3) = sqrt2*g*h; deformation_gradient_mandel_tensor(2,4) = sqrt2*h*i; deformation_gradient_mandel_tensor(2,5) = sqrt2*g*i;

  // Shear component: 12
  deformation_gradient_mandel_tensor(3,0) = sqrt2*a*d; deformation_gradient_mandel_tensor(3,1) = sqrt2*b*e; deformation_gradient_mandel_tensor(3,2) = sqrt2*c*f;
  deformation_gradient_mandel_tensor(3,3) = a*e+b*d;  deformation_gradient_mandel_tensor(3,4) = b*f+c*e; deformation_gradient_mandel_tensor(3,5) = a*f+c*d;

  // Shear component: 23
  deformation_gradient_mandel_tensor(4,0) = sqrt2*d*g; deformation_gradient_mandel_tensor(4,1) = sqrt2*e*h; deformation_gradient_mandel_tensor(4,2) = sqrt2*f*i;
  deformation_gradient_mandel_tensor(4,3) = d*h+e*g;  deformation_gradient_mandel_tensor(4,4) = e*i+f*h; deformation_gradient_mandel_tensor(4,5) = d*i+f*g;

  // Shear component: 13
  deformation_gradient_mandel_tensor(5,0) = sqrt2*a*g; deformation_gradient_mandel_tensor(5,1) = sqrt2*b*h; deformation_gradient_mandel_tensor(5,2) = sqrt2*c*i;
  deformation_gradient_mandel_tensor(5,3) = a*h+b*g;  deformation_gradient_mandel_tensor(5,4) = b*i+c*h; deformation_gradient_mandel_tensor(5,5) = a*i+c*g;
  // clang-format on

  return deformation_gradient_mandel_tensor;
}

//! Compute principal stress/strain from given stress/strain in matrix form
inline const Eigen::Matrix<double, 3, 1> mpm::math::principal_tensor(
    const Eigen::Matrix<double, 3, 3>& matrix_tensor) {

  Eigen::Matrix<double, 3, 1> principal_tensor;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(matrix_tensor);
  principal_tensor = es.eigenvalues();

  // Sort principal tensor, 0: major, 1: intermediate, 2: minor
  std::swap(principal_tensor[0], principal_tensor[2]);

  return principal_tensor;
}

//! Compute principal stress/strain from given stress/strain in matrix form
inline const Eigen::Matrix<double, 3, 1> mpm::math::principal_tensor(
    const Eigen::Matrix<double, 3, 3>& matrix_tensor,
    Eigen::Matrix<double, 3, 3>& directors) {

  Eigen::Matrix<double, 3, 1> principal_tensor;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(matrix_tensor);
  principal_tensor = es.eigenvalues();
  directors = es.eigenvectors();

  // Sort principal tensor and directors
  std::swap(principal_tensor[0], principal_tensor[2]);
  Eigen::Matrix<double, 3, 1> temp_vector = directors.col(0);
  directors.col(0) = directors.col(2);
  directors.col(2) = temp_vector;

  return principal_tensor;
}
