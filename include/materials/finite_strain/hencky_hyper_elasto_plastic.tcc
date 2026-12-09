//! Read material properties
template <unsigned Tdim>
mpm::HenckyHyperElastoPlastic<Tdim>::HenckyHyperElastoPlastic(
    unsigned id, const Json& material_properties)
    : Material<Tdim>(id, material_properties) {
  try {
    density_ = material_properties.at("density").template get<double>();
    youngs_modulus_ =
        material_properties.at("youngs_modulus").template get<double>();
    poisson_ratio_ =
        material_properties.at("poisson_ratio").template get<double>();

    // MCC parameters; compression-positive pc
    pc0_ = material_properties.at("pc0").template get<double>();
    m_ = material_properties.at("m").template get<double>();
    lambda_hat_ = material_properties.at("lambda_hat").template get<double>();
    kappa_hat_ = material_properties.at("kappa_hat").template get<double>();
    if (pc0_ <= 0.0 || m_ <= 0.0 || lambda_hat_ <= kappa_hat_ ||
        kappa_hat_ < 0.0)
      throw std::invalid_argument("Invalid finite-strain MCC parameters");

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

//! Return elastic tensor
template <unsigned Tdim>
bool mpm::HenckyHyperElastoPlastic<Tdim>::compute_elastic_tensor() {
  const double a1 = lambda_ + 2. * mu_;
  const double a2 = lambda_;

  // clang-format off
  // compute elasticityTensor
  de_ = Eigen::Matrix<double, 6, 6>::Zero();
  de_(0,0)=a1;    de_(0,1)=a2;    de_(0,2)=a2;
  de_(1,0)=a2;    de_(1,1)=a1;    de_(1,2)=a2;
  de_(2,0)=a2;    de_(2,1)=a2;    de_(2,2)=a1;
  de_(3,3)=mu_;   de_(4,4)=mu_;   de_(5,5)=mu_;
  // clang-format on
  return true;
}

// Read helper fn sym 3x3 tensor into state vars
template <unsigned Tdim>
Eigen::Matrix3d mpm::HenckyHyperElastoPlastic<Tdim>::read_sym_tensor(
    const mpm::dense_map* state_vars, const std::string& prefix) {
  Eigen::Matrix3d tensor;
  const double xx = state_vars->at(prefix + "_xx");
  const double yy = state_vars->at(prefix + "_yy");
  const double zz = state_vars->at(prefix + "_zz");
  const double xy = state_vars->at(prefix + "_xy");
  const double yz = state_vars->at(prefix + "_yz");
  const double zx = state_vars->at(prefix + "_zx");
  // clang-format off
  tensor << xx, xy, zx,
            xy, yy, yz,
            zx, yz, zz;
  // clang-format on
  return tensor;
}

//! Write helper fn from state vars into sym 3x3 tensor
template <unsigned Tdim>
void mpm::HenckyHyperElastoPlastic<Tdim>::write_sym_tensor(
    const Eigen::Matrix3d& tensor, const std::string& prefix,
    mpm::dense_map* state_vars) {
  (*state_vars)[prefix + "_xx"] = tensor(0, 0);
  (*state_vars)[prefix + "_yy"] = tensor(1, 1);
  (*state_vars)[prefix + "_zz"] = tensor(2, 2);
  (*state_vars)[prefix + "_xy"] = tensor(0, 1);
  (*state_vars)[prefix + "_yz"] = tensor(1, 2);
  (*state_vars)[prefix + "_zx"] = tensor(2, 0);
}

// Invert non-zero initial Cauchy stress into initial elastic b_e^0
// One time operation, and initial plastic strain not computed.
template <unsigned Tdim>
void mpm::HenckyHyperElastoPlastic<Tdim>::initialise_elastic_state_from_stress(
    const Vector6d& initial_stress,
    const Eigen::Matrix3d& deformation_gradient,
    mpm::dense_map* state_vars) const {  // state_vars needs to be modifiable
  if (state_vars->at("be_initialised") > 0.5) return; // ideally 0.0 on first run, just to be safe
  (*state_vars)["be_initialised"] = 1.0;

  if (initial_stress.norm() <= 1.E-14) return; // check for zero stres, but to review limit choice

  const double j0 = deformation_gradient.determinant();  // initial Jacobian
  const Eigen::Matrix3d tau0 =
      j0 * mpm::math::matrix_form<3>(initial_stress, 1.0);
  Eigen::Matrix3d directors = Eigen::Matrix3d::Zero();  // initial principal axes
  const Eigen::Vector3d principal_tau0 =
      mpm::math::principal_tensor(tau0, directors);

  const Eigen::Vector3d eps0_prin =
      de_.block<3, 3>(0, 0).inverse() * principal_tau0;  // initial principal Hencky strain. Ce only from principal basis
  const Eigen::Matrix3d be0 =
      directors * (2.0 * eps0_prin.array()).exp().matrix().asDiagonal() * //initial left Be tensor
      directors.transpose();
  // initialising in both be (commited) and be_trial (trial)
  write_sym_tensor(be0, "be", state_vars);
  write_sym_tensor(be0, "be_trial", state_vars);

  const double ev0 = eps0_prin.sum();  // initial volumetric Hencky strain
  const Eigen::Vector3d dev0 = eps0_prin.array() - ev0 / 3.0;  //initial deviatoric Hencky strain
  (*state_vars)["ev"] = ev0;
  (*state_vars)["es"] = std::sqrt(2.0 / 3.0) * dev0.norm();

  // Warn if initial stress is outside initial MCC yield locus
  // Compute vol, dev & pc stress invariants. Check yield
  const double p0 = -principal_tau0.sum() / 3.0;
  const double q0 =
      std::sqrt(1.5) * (principal_tau0.array() + p0).matrix().norm();
  const double pc0 = state_vars->at("pc");
  const double f0 = q0 * q0 / (m_ * m_) + p0 * (p0 - pc0);
  if (f0 > 1.E-10 * std::max(1.0, pc0 * pc0)) {  //hard-coded f0 tolerance, to review
    console_->warn(
        "Initial stress lies outside initial MCC yield surface "
        "(p0 = {}, q0 = {}, pc0 = {}, f0 = {})",
        p0, q0, pc0, f0);
  }
}

//! Build 3x3 MCC return-mapping Jacobian and optional trial-strain derivative
template <unsigned Tdim>
void mpm::HenckyHyperElastoPlastic<Tdim>::compute_local_mcc_derivatives(
    double ev, double es, double dphi, double pc, double bulk_modulus,
    double theta, double yield_scale, Eigen::Matrix3d* jacobian,
    Eigen::Matrix<double, 3, 2>* dr_dtrial) const {
  const double p = -bulk_modulus * ev;
  const double q = 3.0 * mu_ * es;

  jacobian->setZero();
  (*jacobian)(0, 0) = 1.0 + dphi * (2.0 * bulk_modulus + theta * pc);
  (*jacobian)(0, 2) = pc - 2.0 * p;
  (*jacobian)(1, 1) = 1.0 + 6.0 * mu_ * dphi / (m_ * m_);
  (*jacobian)(1, 2) = 2.0 * q / (m_ * m_);
  (*jacobian)(2, 0) =
      (-bulk_modulus * (2.0 * p - pc) - theta * p * pc) / yield_scale;
  (*jacobian)(2, 1) = (6.0 * mu_ * q / (m_ * m_)) / yield_scale;

  if (dr_dtrial != nullptr) {
    dr_dtrial->setZero();
    (*dr_dtrial)(0, 0) = -(1.0 + dphi * theta * pc);
    (*dr_dtrial)(1, 1) = -1.0;
    (*dr_dtrial)(2, 0) = (theta * p * pc) / yield_scale;
  }
}

//! Compute stress
template <unsigned Tdim>
Eigen::Matrix<double, 6, 1> mpm::HenckyHyperElastoPlastic<Tdim>::compute_stress(
    const Vector6d& stress,
    const Eigen::Matrix<double, 3, 3>& deformation_gradient,
    const Eigen::Matrix<double, 3, 3>& deformation_gradient_increment,
    const ParticleBase<Tdim>* ptr, mpm::dense_map* state_vars, double dt) {

  // Invert initial stress into b_e^0 if this is the first call
  this->initialise_elastic_state_from_stress(stress, deformation_gradient,
                                              state_vars);

  // Updated deformation gradient
  const Eigen::Matrix<double, 3, 3> updated_deformation_gradient =
      deformation_gradient_increment * deformation_gradient;
  const double updated_jacobian = updated_deformation_gradient.determinant();

  // Last known elastic status - elastic left Cauchy-Green tensor from history
  const Eigen::Matrix<double, 3, 3> previous_elastic_tensor =
      read_sym_tensor(state_vars, "be");
  
  // [DEBUG] Check deformation gradient during global Newton iterations
  console_->info(
      "MCC incremental F: Fxx = {}, Fyy = {}, Fzz = {}",
      deformation_gradient_increment(0, 0),
      deformation_gradient_increment(1, 1),
      deformation_gradient_increment(2, 2));

  console_->info(
      "MCC total F: Fxx = {}, Fyy = {}, Fzz = {}",
      deformation_gradient(0, 0),
      deformation_gradient(1, 1),
      deformation_gradient(2, 2));
      
  // Compute and store trial left Cauchy-Green tensor
  const Eigen::Matrix<double, 3, 3> left_cauchy_green_tensor =
      deformation_gradient_increment * previous_elastic_tensor *
      deformation_gradient_increment.transpose();
  write_sym_tensor(left_cauchy_green_tensor, "be_trial", state_vars);

  // Principal values of trial left Cauchy-Green strain
  Eigen::Matrix<double, 3, 3> directors = Eigen::Matrix<double, 3, 3>::Zero();
  const Eigen::Matrix<double, 3, 1> principal_left_cauchy_green_strain =
      mpm::math::principal_tensor(left_cauchy_green_tensor, directors);

  // Principal values of Hencky (logarithmic) strain (isotropy assumption)
  const Eigen::Matrix<double, 3, 1> principal_hencky_strain =
      0.5 * principal_left_cauchy_green_strain.array().log();

  // Principal values of trial Kirchhoff stress (elastic predictor)
  Eigen::Matrix<double, 3, 1> principal_kirchhoff_stress =
      de_.block(0, 0, 3, 3) * principal_hencky_strain;

  // Based on Borja and Tamagnini (1998), yield function dependencies
  // Use compression-positive p and pc, with tension-positive Kirchhoff stress.
  const double bulk_modulus = lambda_ + 2.0 * mu_ / 3.0;
  const double pc_n = state_vars->at("pc");  // preconsolidation pressure from history
  const double p_trial = -principal_kirchhoff_stress.sum() / 3.0;
  const Eigen::Vector3d trial_deviatoric_stress =
      principal_kirchhoff_stress.array() + p_trial; // recall tau is compression-negative
  const double q_trial = std::sqrt(1.5) * trial_deviatoric_stress.norm();
  const double f_trial = q_trial * q_trial / (m_ * m_) +
                         p_trial * (p_trial - pc_n);
  const double yield_tolerance = 1.E-10 * std::max(1.0, pc_n * pc_n);  // for dim consistency with f_trial, to review
  Eigen::Vector3d corrected_hencky_strain = principal_hencky_strain;
  double pc_updated = pc_n;
  double plastic_volumetric_increment = 0.0;

  if (f_trial > yield_tolerance) {
    // [DEBUG] Inspect elastic trial state
    std::cout << "MCC trial state:"
              << " p_trial = " << p_trial
              << " q_trial = " << q_trial
              << " pc_n = " << pc_n
              << " f_trial = " << f_trial
              << " yield_tolerance = " << yield_tolerance
              << std::endl;

    // Three unknowns: elastic volumetric strain, deviatoric invariant,
    // and plastic multiplier.
    const double ev_trial = principal_hencky_strain.sum();
    const Eigen::Vector3d dev_trial =
        principal_hencky_strain.array() - ev_trial / 3.0;
    const double es_trial = std::sqrt(2.0 / 3.0) * dev_trial.norm();
    const double theta = 1.0 / (lambda_hat_ - kappa_hat_);
    Eigen::Vector3d x(ev_trial, es_trial, 0.0);

    // residual lambda function for local yield state Newton iteration
    auto residual = [&](const Eigen::Vector3d& unks) -> Eigen::Vector3d {
      const double ev = unks(0), es = unks(1), dphi = unks(2);
      const double p = -bulk_modulus * ev;
      const double q = 3.0 * mu_ * es;
      const double pc = pc_n * std::exp(theta * (ev - ev_trial));
      Eigen::Vector3d r;
      // Compression-positive p reverses the volumetric flow sign.
      // Referring to Eqs. (3.29), (3.31), and (3.2) for residual forms.
      r(0) = ev - ev_trial + dphi * (pc - 2.0 * p);
      r(1) = es - es_trial + dphi * (2.0 * q / (m_ * m_));
      r(2) = (q * q / (m_ * m_) + p * (p - pc)) /
             std::max(1.0, pc_n * pc_n);  // Normalise yield function.
      return r;
    };

    bool converged = false;
    for (unsigned iter = 0; iter < 60; ++iter) {
      // Evaluate residual at current Newton estimate
      const Eigen::Vector3d r = residual(x);

      // Check convergence using maximum residual norm, to review convergence limit
      if (r.cwiseAbs().maxCoeff() < 1.E-10) {
        converged = true;
        break;
      }

      // Current local Newton unknowns
      const double ev = x(0);
      const double es = x(1);
      const double dphi = x(2);

      // Current stress invariants and hardening
      const double pc = pc_n * std::exp(theta * (ev - ev_trial));
      const double yield_scale = std::max(1.0, pc_n * pc_n);

      // Compute analytical local MCC Jacobian
      Eigen::Matrix3d jacobian;
      this->compute_local_mcc_derivatives(ev, es, dphi, pc, bulk_modulus,
                                          theta, yield_scale, &jacobian,
                                          nullptr);

      // Solve local Newton-Raphson, dx is increment to current unknowns x
      const Eigen::Vector3d dx = jacobian.fullPivLu().solve(-r);
      if (!dx.allFinite())
        throw std::runtime_error("MCC local Newton singularity");

      // Backtracking line search, to check if the candidate update reduces the residual norm
      double scale = 1.0;
      bool accepted = false;
      for (unsigned ls = 0; ls < 24; ++ls) {
        const Eigen::Vector3d candidate = x + scale * dx;
        if (candidate(1) >= -1.E-12 && candidate(2) >= -1.E-12 &&
            residual(candidate).norm() < r.norm()) {
          x = candidate;
          accepted = true;
          break;
        }
        scale *= 0.5;
      }
      if (!accepted)
        throw std::runtime_error("MCC local Newton line search failed");
    }

    if (!converged)
      throw std::runtime_error("MCC local Newton did not converge");

    const double ev = x(0);
    const double es = std::max(0.0, x(1));  // force correction of es incase of -ve, to review
    pc_updated = pc_n * std::exp(theta * (ev - ev_trial));
    plastic_volumetric_increment = ev_trial - ev;
    corrected_hencky_strain = Eigen::Vector3d::Constant(ev / 3.0); // elastic volumetric strain
    if (es_trial > 1.E-14)  // to review limit, will have issues as es_trial -> 0
      corrected_hencky_strain += (es / es_trial) * dev_trial;
    principal_kirchhoff_stress =
        de_.block(0, 0, 3, 3) * corrected_hencky_strain;
    (*state_vars)["yield_state"] = 1.0;  // material has yielded
    (*state_vars)["ev"] = ev;
    (*state_vars)["es"] = es;
    (*state_vars)["dphi"] = x(2);
  } else {  // Elastic step, no plastic correction
    (*state_vars)["yield_state"] = 0.0;
    const double ev_el = principal_hencky_strain.sum();
    const Eigen::Vector3d dev_el =
        principal_hencky_strain.array() - ev_el / 3.0;
    (*state_vars)["ev"] = ev_el;
    (*state_vars)["es"] = std::sqrt(2.0 / 3.0) * dev_el.norm();
    (*state_vars)["dphi"] = 0.0;
  }
  (*state_vars)["pc"] = pc_updated;
  (*state_vars)["plastic_volumetric_strain"] +=
      plastic_volumetric_increment;

  // Reconstruct corrected elastic left Cauchy-Green tensor
  const Eigen::Matrix3d corrected_left_cauchy_green_tensor =
      directors * (2.0 * corrected_hencky_strain.array()).exp().matrix()
                      .asDiagonal() * directors.transpose();

  // Principal values of Cauchy stress
  const Eigen::Matrix<double, 3, 3> principal_cauchy_stress =
      1.0 / updated_jacobian * principal_kirchhoff_stress.asDiagonal();

  // Cauchy stress
  const Eigen::Matrix<double, 3, 3> cauchy_stress =
      directors * principal_cauchy_stress * directors.transpose();

  // Convert to Voigt notation
  Eigen::Matrix<double, 6, 1> cauchy_stress_vector;
  cauchy_stress_vector(0) = cauchy_stress(0, 0);
  cauchy_stress_vector(1) = cauchy_stress(1, 1);
  cauchy_stress_vector(2) = cauchy_stress(2, 2);
  cauchy_stress_vector(3) = cauchy_stress(0, 1);
  cauchy_stress_vector(4) = cauchy_stress(1, 2);
  cauchy_stress_vector(5) = cauchy_stress(2, 0);

  // Store corrected elastic history in the supplied state map.
  // In implicit Newmark, the caller supplies a temporary copy until convergence.
  write_sym_tensor(corrected_left_cauchy_green_tensor, "be", state_vars);

  return cauchy_stress_vector;
}

//! Compute consistent tangent matrix (modified)
template <unsigned Tdim>
Eigen::Matrix<double, 6, 6>
    mpm::HenckyHyperElastoPlastic<Tdim>::compute_consistent_tangent_matrix(
        const Vector6d& stress, const Vector6d& prev_stress,
        const Eigen::Matrix<double, 3, 3>& deformation_gradient,
        const Eigen::Matrix<double, 3, 3>& deformation_gradient_increment,
        const ParticleBase<Tdim>* ptr, mpm::dense_map* state_vars, double dt,
        double lin_v, double lin_a) {

  // Invert initial stress into b_e^0 if called first (e.g. step-0 predictor)
  this->initialise_elastic_state_from_stress(prev_stress, deformation_gradient,
                                              state_vars);

  // Updated deformation gradient
  const Eigen::Matrix<double, 3, 3> updated_deformation_gradient =
      deformation_gradient_increment * deformation_gradient;
  const double updated_jacobian = updated_deformation_gradient.determinant();

  // Use trial b_e (same kinematics & eigenvectors as compute_stress predictor)
  const Eigen::Matrix3d left_cauchy_green_tensor =
      read_sym_tensor(state_vars, "be_trial");

  // Principal values of trial left Cauchy-Green strain
  Eigen::Matrix<double, 3, 3> directors = Eigen::Matrix<double, 3, 3>::Zero();
  const Eigen::Matrix<double, 3, 1> principal_left_cauchy_green_strain =
      mpm::math::principal_tensor(left_cauchy_green_tensor, directors);

  // Spectral coefficients of logarithmic strain in principal space
  Eigen::Matrix<double, 3, 3> log_derivative =
      Eigen::Matrix<double, 3, 3>::Zero();

  for (unsigned i = 0; i < 3; ++i) {
    for (unsigned j = 0; j < 3; ++j) {
      const double bi = principal_left_cauchy_green_strain(i);
      const double bj = principal_left_cauchy_green_strain(j);

      if (bi == bj) {
        log_derivative(i, j) = 1.0 / bi;
      } else {
        const double r = (bi - bj) / (bi + bj);
        log_derivative(i, j) = (2.0 / (bi + bj)) * (std::atanh(r) / r);
      }
    }
  }

  // Algorithmic tangent in Hencky strain space (replaces de_ when yielding)
  Eigen::Matrix<double, 6, 6> d_alg = de_;

  if (state_vars->at("yield_state") > 0.5) {
    const Eigen::Vector3d eps_trial =
        0.5 * principal_left_cauchy_green_strain.array().log();
    const double ev_trial = eps_trial.sum();
    const Eigen::Vector3d dev_trial = eps_trial.array() - ev_trial / 3.0;
    const double es_trial = std::sqrt(2.0 / 3.0) * dev_trial.norm();

    const double ev = state_vars->at("ev");
    const double es = state_vars->at("es");
    const double dphi = state_vars->at("dphi");
    const double pc = state_vars->at("pc");

    const double bulk_modulus = lambda_ + 2.0 * mu_ / 3.0;
    const double theta = 1.0 / (lambda_hat_ - kappa_hat_);  // hardening coefficient
    const double yield_scale = std::max(1.0, pc * pc);

    Eigen::Matrix3d jacobian;
    Eigen::Matrix<double, 3, 2> dr_dtrial;
    this->compute_local_mcc_derivatives(ev, es, dphi, pc, bulk_modulus, theta,
                                        yield_scale, &jacobian, &dr_dtrial);

    // Sensitivity of (ev, es, dphi) w.r.t. (ev_trial, es_trial)
    const Eigen::Matrix<double, 3, 2> d_unks_d_trial =
        jacobian.fullPivLu().solve(-dr_dtrial);
    const double svv = d_unks_d_trial(0, 0);
    const double svs = d_unks_d_trial(0, 1);
    const double ssv = d_unks_d_trial(1, 0);
    const double sss = d_unks_d_trial(1, 1);

    // 2nd order identity tensor in Voigt notation
    Eigen::Matrix<double, 6, 1> ones_v = Eigen::Matrix<double, 6, 1>::Zero();
    ones_v(0) = 1.0;
    ones_v(1) = 1.0;
    ones_v(2) = 1.0;

    // symmetric identity tensor with only diagonals. Note shear components
    Eigen::Matrix<double, 6, 6> i_sym_v = Eigen::Matrix<double, 6, 6>::Zero();
    i_sym_v(0, 0) = 1.0;
    i_sym_v(1, 1) = 1.0;
    i_sym_v(2, 2) = 1.0;
    i_sym_v(3, 3) = 0.5;
    i_sym_v(4, 4) = 0.5;
    i_sym_v(5, 5) = 0.5;

    // Deviatoric projection tensor in Voigt notation
    const Eigen::Matrix<double, 6, 6> i_dev_v =
        i_sym_v - (1.0 / 3.0) * ones_v * ones_v.transpose();

    if (es_trial > 1.E-14) {
      const double shear_scale = es / es_trial;
      const Eigen::Vector3d n_prin = dev_trial / dev_trial.norm();
      const Eigen::Matrix3d n_mat =
          directors * n_prin.asDiagonal() * directors.transpose();
      Eigen::Matrix<double, 6, 1> n_v;
      n_v << n_mat(0, 0), n_mat(1, 1), n_mat(2, 2),
             n_mat(0, 1), n_mat(1, 2), n_mat(2, 0);

      d_alg = (bulk_modulus * svv) * (ones_v * ones_v.transpose()) +
              (std::sqrt(2.0 / 3.0) * bulk_modulus * svs) *
                  (ones_v * n_v.transpose()) +
              (std::sqrt(6.0) * mu_ * ssv) * (n_v * ones_v.transpose()) +
              (2.0 * mu_ * (sss - shear_scale)) * (n_v * n_v.transpose()) +
              (2.0 * mu_ * shear_scale) * i_dev_v;
    } else {
      d_alg = (bulk_modulus * svv) * (ones_v * ones_v.transpose()) +
              (2.0 * mu_ * sss) * i_dev_v;
    }
  }

  // Hencky strain derivatives for six Voigt perturbations
  Eigen::Matrix<double, 6, 6> hencky_derivative =
      Eigen::Matrix<double, 6, 6>::Zero();

  for (unsigned a = 0; a < 6; ++a) {
    // Symmetric displacement-gradient perturbation (d - stretching)
    // Construct basis perturbation d^(a)
    // Calculate dB and dE
    // Store result in column a
    Eigen::Matrix<double, 3, 3> d = Eigen::Matrix<double, 3, 3>::Zero();

    if (a == 0) d(0, 0) = 1.0;  // perturb x
    if (a == 1) d(1, 1) = 1.0;  // perturb y
    if (a == 2) d(2, 2) = 1.0;  // perturb z

    if (a == 3) {  // perturb xy
      d(0, 1) = 0.5;
      d(1, 0) = 0.5;
    }

    if (a == 4) {  // perturb yz
      d(1, 2) = 0.5;
      d(2, 1) = 0.5;
    }

    if (a == 5) {  // perturb zx
      d(2, 0) = 0.5;
      d(0, 2) = 0.5;
    }

    // Directional derivative of left Cauchy-Green tensor
    const Eigen::Matrix<double, 3, 3> dB =
        d * left_cauchy_green_tensor + left_cauchy_green_tensor * d;

    // Transform perturbation into principal coordinates
    const Eigen::Matrix<double, 3, 3> dB_principal =
        directors.transpose() * dB * directors;

    // Frechet derivative of logarithmic strain
    const Eigen::Matrix<double, 3, 3> dE_principal =
        0.5 * log_derivative.cwiseProduct(dB_principal);

    // Transform Hencky strain derivative to global coordinates
    const Eigen::Matrix<double, 3, 3> dE =
        directors * dE_principal * directors.transpose();

    // Store tensor components in Voigt order, each column corresponds to a
    // perturbation
    hencky_derivative(0, a) = dE(0, 0);
    hencky_derivative(1, a) = dE(1, 1);
    hencky_derivative(2, a) = dE(2, 2);
    hencky_derivative(3, a) = 2.0 * dE(0, 1);
    hencky_derivative(4, a) = 2.0 * dE(1, 2);
    hencky_derivative(5, a) = 2.0 * dE(2, 0);
  }

  // Stretching contribution to spatial constitutive tangent
  const Eigen::Matrix<double, 6, 6> stretching_tangent =
      (d_alg * hencky_derivative) / updated_jacobian;

  // Stress correction to spatial material tangent
  const Eigen::Matrix3d sigma = mpm::math::matrix_form<3>(stress, 1.0);

  // Index mapping for Voigt notation
  const int idx[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {1, 2}, {2, 0}};

  Eigen::Matrix<double, 6, 6> stress_correction;

  for (int a = 0; a < 6; ++a) {
    for (int b = 0; b < 6; ++b) {
      const int i = idx[a][0], j = idx[a][1];
      const int k = idx[b][0], l = idx[b][1];

      stress_correction(a, b) =
          -0.5 * ((i == k) * sigma(l, j) + (i == l) * sigma(k, j) +
                  (j == k) * sigma(i, l) + (j == l) * sigma(i, k));
    }
  }

  // Complete spatial material tangent
  const Eigen::Matrix<double, 6, 6> const_tangent =
      stretching_tangent + stress_correction;
  return const_tangent;
}