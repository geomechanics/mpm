#include <cmath>
#include <limits>

#include "Eigen/Dense"
#include "catch.hpp"
#include "json.hpp"

#include "cell.h"
#include "greenlagrange_hyper_elastic.h"
#include "material.h"
#include "node.h"
#include "particle_finite_strain.h"

//! Check GreenLagrangeHyperElastic class in 2D
//! Saint Venant-Kirchhoff hyperelasticity
TEST_CASE("GreenLagrangeHyperElastic is checked in 2D",
          "[material][greenlagrange_hyper_elastic][2D]") {
  // Tolerance
  const double Tolerance = 1.E-7;

  const unsigned Dim = 2;

  const double dt = 1.0;

  // Add particle
  mpm::Index pid = 0;
  Eigen::Matrix<double, Dim, 1> coords;
  coords.setZero();
  auto particle = std::make_shared<mpm::Particle<Dim>>(pid, coords);

  // Initialise material
  Json jmaterial;
  jmaterial["density"] = 1000.;
  jmaterial["youngs_modulus"] = 1.0E+7;
  jmaterial["poisson_ratio"] = 0.3;

  //! Check for id = 0
  SECTION("GreenLagrangeHyperElastic id is zero") {
    unsigned id = 0;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic2D", std::move(id), jmaterial);
    REQUIRE(material->id() == 0);
  }

  //! Check for positive id
  SECTION("GreenLagrangeHyperElastic id is positive") {
    //! Check for id is a positive value
    unsigned id = std::numeric_limits<unsigned>::max();
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic2D", std::move(id), jmaterial);
    REQUIRE(material->id() == std::numeric_limits<unsigned>::max());
  }

  //! Check failed initialisation
  SECTION("GreenLagrangeHyperElastic failed initialisation") {
    unsigned id = 0;
    auto logger = std::make_unique<spdlog::logger>("GreenLagrange_Test",
                                                   mpm::stdout_sink);
    // Initialise material
    Json jmaterial;
    jmaterial["density"] = 1000.;
    jmaterial["poisson_ratio"] = 0.3;
    try {
      auto material =
          Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()
              ->create("GreenLagrangeHyperElastic2D", std::move(id), jmaterial);
    } catch (std::exception& except) {
      logger->error("GreenLagrangeHyperElastic initialization failed: {}",
                    except.what());
    }
  }

  //! Check material properties
  SECTION("GreenLagrangeHyperElastic check material properties") {
    unsigned id = 0;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic2D", std::move(id), jmaterial);
    REQUIRE(material->id() == 0);

    // Get material properties
    REQUIRE(material->template property<double>("density") ==
            Approx(jmaterial["density"]).epsilon(Tolerance));
    REQUIRE(material->template property<double>("youngs_modulus") ==
            Approx(jmaterial["youngs_modulus"]).epsilon(Tolerance));
    REQUIRE(material->template property<double>("poisson_ratio") ==
            Approx(jmaterial["poisson_ratio"]).epsilon(Tolerance));

    // Check if state variable is initialised
    SECTION("State variable is initialised") {
      mpm::dense_map state_variables = material->initialise_state_variables();
      REQUIRE(state_variables.empty() == true);
      const std::vector<std::string> state_vars = {};
      auto state_vars_test = material->state_variables();
      REQUIRE(state_vars == state_vars_test);
    }
  }

  SECTION("GreenLagrangeHyperElastic check stresses") {
    unsigned id = 0;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic2D", std::move(id), jmaterial);
    REQUIRE(material->id() == 0);

    // Initialise stress
    mpm::Material<Dim>::Vector6d stress;
    stress.setZero();
    REQUIRE(stress(0) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(1) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(2) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(3) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(4) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(5) == Approx(0.).epsilon(Tolerance));
    mpm::Material<Dim>::Vector6d updated_stress;
    updated_stress.setZero();

    // Initialise deformation gradient
    Eigen::Matrix<double, 3, 3> deformation_gradient;
    deformation_gradient.setIdentity();

    // Initialise deformation gradient increment
    Eigen::Matrix<double, 3, 3> deformation_gradient_increment;
    deformation_gradient_increment.setIdentity();

    // Compute updated stress
    mpm::dense_map state_vars = material->initialise_state_variables();
    updated_stress = material->compute_stress(
        updated_stress, deformation_gradient, deformation_gradient_increment,
        particle.get(), &state_vars, dt);

    // Check stressees
    REQUIRE(updated_stress(0) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(1) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(2) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(3) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(4) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(5) == Approx(0.000000e+00).epsilon(Tolerance));

    // Set deformation gradient increment
    deformation_gradient_increment(0, 0) = 1.2;
    deformation_gradient_increment(1, 1) = 1.5;

    // Reset stress
    updated_stress.setZero();

    // Compute updated stress
    updated_stress = material->compute_stress(
        updated_stress, deformation_gradient, deformation_gradient_increment,
        particle.get(), &state_vars, dt);

    // Check stressees
    REQUIRE(updated_stress(0) ==
            Approx(5.25384615384615e+06).epsilon(Tolerance));
    REQUIRE(updated_stress(1) ==
            Approx(1.21033653846154e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(2) ==
            Approx(2.70833333333333e+06).epsilon(Tolerance));
    REQUIRE(updated_stress(3) ==
            Approx(0.00000000000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(4) ==
            Approx(0.00000000000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(5) ==
            Approx(0.00000000000000e+00).epsilon(Tolerance));

    // Set deformation gradient increment
    deformation_gradient_increment.setIdentity();
    deformation_gradient_increment(0, 0) = 1.2;
    deformation_gradient_increment(0, 1) = 0.6;
    deformation_gradient_increment(1, 0) = 0.3;
    deformation_gradient_increment(1, 1) = 1.5;

    // Reset stress
    updated_stress.setZero();

    // Compute updated stress
    updated_stress = material->compute_stress(
        updated_stress, deformation_gradient, deformation_gradient_increment,
        particle.get(), &state_vars, dt);

    // Check stressees
    REQUIRE(updated_stress(0) ==
            Approx(1.40470085470085e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(1) ==
            Approx(2.01303418803419e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(2) ==
            Approx(3.81054131054131e+06).epsilon(Tolerance));
    REQUIRE(updated_stress(3) ==
            Approx(1.41944444444444e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(4) ==
            Approx(0.00000000000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(5) ==
            Approx(0.00000000000000e+00).epsilon(Tolerance));

    // Compute consistent tangent matrix
    auto de = material->compute_consistent_tangent_matrix(
        updated_stress, stress, deformation_gradient,
        deformation_gradient_increment, particle.get(), &state_vars, dt);

    // Values of reduced constitutive relations matrix
    // Reference spatial Truesdell tangent for SVK hyperelasticity,
    // computed independently using B = F * F.transpose().
    Eigen::Matrix<double, 6, 6> de_check;
    // clang-format off
    de_check <<
      2.692307692308e+07, 2.253846153846e+07, 6.410256410256e+06, 1.884615384615e+07, 0.000000000000e+00, 0.000000000000e+00,
      2.253846153846e+07, 4.550000000000e+07, 8.333333333333e+06, 2.450000000000e+07, 0.000000000000e+00, 0.000000000000e+00,
      6.410256410256e+06, 8.333333333333e+06, 8.309591642925e+06, 4.487179487179e+06, 0.000000000000e+00, 0.000000000000e+00,
      1.884615384615e+07, 2.450000000000e+07, 4.487179487179e+06, 1.942307692308e+07, 0.000000000000e+00, 0.000000000000e+00,
      0.000000000000e+00, 0.000000000000e+00, 0.000000000000e+00, 0.000000000000e+00, 5.555555555556e+06, 2.991452991453e+06,
      0.000000000000e+00, 0.000000000000e+00, 0.000000000000e+00, 0.000000000000e+00, 2.991452991453e+06, 4.273504273504e+06;
    // clang-format on
    // Check cell stiffness matrix
    for (unsigned i = 0; i < de.rows(); ++i)
      for (unsigned j = 0; j < de.cols(); ++j)
        REQUIRE(de(i, j) == Approx(de_check(i, j)).epsilon(Tolerance));
  }

  SECTION("GreenLagrangeHyperElastic check rigid rotation") {
    unsigned id = 0;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic2D", std::move(id), jmaterial);
    mpm::dense_map state_vars = material->initialise_state_variables();
    mpm::Material<Dim>::Vector6d stress = mpm::Material<Dim>::Vector6d::Zero();
    Eigen::Matrix3d F = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d F_inc = Eigen::Matrix3d::Identity();
    const double theta = 0.7;
    F_inc(0, 0) = std::cos(theta);
    F_inc(0, 1) = -std::sin(theta);
    F_inc(1, 0) = std::sin(theta);
    F_inc(1, 1) = std::cos(theta);
    const auto updated_stress = material->compute_stress(
        stress, F, F_inc, particle.get(), &state_vars, dt);
    for (unsigned i = 0; i < 6; ++i)
      REQUIRE(std::abs(updated_stress(i)) < 1.E-7);
  }

  SECTION("GreenLagrangeHyperElastic check simple shear stresses") {
    unsigned id = 0;
    jmaterial["density"] = 1000.;
    jmaterial["youngs_modulus"] = 210.E9;
    jmaterial["poisson_ratio"] = 0.3;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic2D", std::move(id), jmaterial);
    REQUIRE(material->id() == 0);
    mpm::dense_map state_vars = material->initialise_state_variables();
    const double G = 8.076923076923077e+10;

    // Shear displacement
    double shear_disp = 10.0;
    int step = 20;
    double shear_inc = shear_disp / double(step);

    // Initialise stress
    mpm::Material<Dim>::Vector6d stress;
    stress.setZero();

    // Assign deformation gradient increment
    Eigen::Matrix<double, 3, 3> F_inc = Eigen::Matrix<double, 3, 3>::Identity();
    F_inc(0, 1) = shear_inc;

    // SVK analytical simple shear: sigma_xy / G = gamma + (1 + lambda/(2*G)) *
    // gamma^3. F = I + gamma e_x (tensor) e_y, with J = 1.
    for (unsigned i = 0; i < step; ++i) {
      particle->assign_deformation_gradient_increment(F_inc);
      Eigen::Matrix3d F = particle->deformation_gradient();

      // Compute updated stress
      stress = material->compute_stress(stress, F, F_inc, particle.get(),
                                        &state_vars, dt);

      // Check stresses
      const double gamma = (i + 1) * shear_inc;
      const double lambda = 210.E9 * 0.3 / (1.3 * 0.4);
      const double expected =
          gamma + (1.0 + lambda / (2.0 * G)) * gamma * gamma * gamma;
      REQUIRE((stress(3) / G) == Approx(expected).epsilon(Tolerance));

      // Update deformation gradient
      particle->update_deformation_gradient();
    }

    // Now increase number of step
    step = 1000;
    shear_inc = shear_disp / double(step);

    // Initialise stress and deformation gradient
    stress.setZero();
    F_inc.setIdentity();
    F_inc(0, 1) = shear_inc;
    particle->assign_deformation_gradient(
        Eigen::Matrix<double, 3, 3>::Identity());

    // Repeat the same analytical shear check with 1000 increments.
    for (unsigned i = 0; i < step; ++i) {
      particle->assign_deformation_gradient_increment(F_inc);
      Eigen::Matrix3d F = particle->deformation_gradient();

      // Compute updated stress
      stress = material->compute_stress(stress, F, F_inc, particle.get(),
                                        &state_vars, dt);

      // Check stresses
      if (i % 10 == 0) {
        const double gamma = (i + 1) * shear_inc;
        const double lambda = 210.E9 * 0.3 / (1.3 * 0.4);
        const double expected =
            gamma + (1.0 + lambda / (2.0 * G)) * gamma * gamma * gamma;
        REQUIRE((stress(3) / G) == Approx(expected).epsilon(Tolerance));
      }

      // Update deformation gradient
      particle->update_deformation_gradient();
    }
  }
}

//! Check GreenLagrangeHyperElastic class in 3D
TEST_CASE("GreenLagrangeHyperElastic is checked in 3D",
          "[material][greenlagrange_hyper_elastic][3D]") {
  // Tolerance
  const double Tolerance = 1.E-7;

  const unsigned Dim = 3;

  const double dt = 1.0;

  // Add particle
  mpm::Index pid = 0;
  Eigen::Matrix<double, Dim, 1> coords;
  coords.setZero();
  auto particle = std::make_shared<mpm::Particle<Dim>>(pid, coords);

  // Initialise material
  Json jmaterial;
  jmaterial["density"] = 1000.;
  jmaterial["youngs_modulus"] = 1.0E+7;
  jmaterial["poisson_ratio"] = 0.3;

  //! Check for id = 0
  SECTION("GreenLagrangeHyperElastic id is zero") {
    unsigned id = 0;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic3D", std::move(id), jmaterial);
    REQUIRE(material->id() == 0);
  }

  SECTION("GreenLagrangeHyperElastic id is positive") {
    //! Check for id is a positive value
    unsigned id = std::numeric_limits<unsigned>::max();
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic3D", std::move(id), jmaterial);
    REQUIRE(material->id() == std::numeric_limits<unsigned>::max());
  }

  //! Check failed initialisation
  SECTION("GreenLagrangeHyperElastic failed initialisation") {
    unsigned id = 0;
    // Initialise material
    Json jmaterial;
    jmaterial["density"] = 1000.;
    jmaterial["poisson_ratio"] = 0.3;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic3D", std::move(id), jmaterial);
  }

  //! Check material properties
  SECTION("GreenLagrangeHyperElastic check material properties") {
    unsigned id = 0;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic3D", std::move(id), jmaterial);
    REQUIRE(material->id() == 0);

    // Get material properties
    REQUIRE(material->template property<double>("density") ==
            Approx(jmaterial["density"]).epsilon(Tolerance));
    REQUIRE(material->template property<double>("youngs_modulus") ==
            Approx(jmaterial["youngs_modulus"]).epsilon(Tolerance));
    REQUIRE(material->template property<double>("poisson_ratio") ==
            Approx(jmaterial["poisson_ratio"]).epsilon(Tolerance));

    // Check if state variable is initialised
    SECTION("State variable is initialised") {
      mpm::dense_map state_variables = material->initialise_state_variables();
      REQUIRE(state_variables.empty() == true);
      const std::vector<std::string> state_vars = {};
      auto state_vars_test = material->state_variables();
      REQUIRE(state_vars == state_vars_test);
    }
  }

  SECTION("GreenLagrangeHyperElastic check stresses") {
    unsigned id = 0;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic3D", std::move(id), jmaterial);
    REQUIRE(material->id() == 0);

    // Initialise stress
    mpm::Material<Dim>::Vector6d stress;
    stress.setZero();
    REQUIRE(stress(0) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(1) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(2) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(3) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(4) == Approx(0.).epsilon(Tolerance));
    REQUIRE(stress(5) == Approx(0.).epsilon(Tolerance));
    mpm::Material<Dim>::Vector6d updated_stress;
    updated_stress.setZero();

    // Initialise deformation gradient
    Eigen::Matrix<double, 3, 3> deformation_gradient;
    deformation_gradient.setIdentity();

    // Initialise deformation gradient increment
    Eigen::Matrix<double, 3, 3> deformation_gradient_increment;
    deformation_gradient_increment.setIdentity();

    // Compute updated stress
    mpm::dense_map state_vars = material->initialise_state_variables();
    updated_stress = material->compute_stress(
        updated_stress, deformation_gradient, deformation_gradient_increment,
        particle.get(), &state_vars, dt);

    // Check stressees
    REQUIRE(updated_stress(0) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(1) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(2) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(3) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(4) == Approx(0.000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(5) == Approx(0.000000e+00).epsilon(Tolerance));

    // Set deformation gradient increment
    deformation_gradient_increment(0, 0) = 1.2;
    deformation_gradient_increment(1, 1) = 1.5;
    deformation_gradient_increment(2, 2) = 0.9;

    // Reset stress
    updated_stress.setZero();

    // Compute updated stress
    updated_stress = material->compute_stress(
        updated_stress, deformation_gradient, deformation_gradient_increment,
        particle.get(), &state_vars, dt);

    // Check stressees
    REQUIRE(updated_stress(0) ==
            Approx(5.35042735042735e+06).epsilon(Tolerance));
    REQUIRE(updated_stress(1) ==
            Approx(1.26869658119658e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(2) ==
            Approx(1.79807692307692e+06).epsilon(Tolerance));
    REQUIRE(updated_stress(3) ==
            Approx(0.00000000000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(4) ==
            Approx(0.00000000000000e+00).epsilon(Tolerance));
    REQUIRE(updated_stress(5) ==
            Approx(0.00000000000000e+00).epsilon(Tolerance));

    // Set deformation gradient increment
    deformation_gradient_increment.setIdentity();
    deformation_gradient_increment(0, 0) = 1.2;
    deformation_gradient_increment(0, 1) = 0.6;
    deformation_gradient_increment(0, 2) = 0.8;
    deformation_gradient_increment(1, 0) = 0.3;
    deformation_gradient_increment(1, 1) = 1.5;
    deformation_gradient_increment(1, 2) = 0.5;
    deformation_gradient_increment(2, 0) = 0.2;
    deformation_gradient_increment(2, 1) = 0.7;
    deformation_gradient_increment(2, 2) = 0.9;

    // Reset stress
    updated_stress.setZero();

    // Compute updated stress
    updated_stress = material->compute_stress(
        updated_stress, deformation_gradient, deformation_gradient_increment,
        particle.get(), &state_vars, dt);

    // Check stressees
    REQUIRE(updated_stress(0) ==
            Approx(5.37588094167041e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(1) ==
            Approx(5.94299182786025e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(2) ==
            Approx(3.06659544159544e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(3) ==
            Approx(4.88763307842255e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(4) ==
            Approx(4.05026990553306e+07).epsilon(Tolerance));
    REQUIRE(updated_stress(5) ==
            Approx(3.71643049932524e+07).epsilon(Tolerance));

    // Compute consistent tangent matrix
    auto de = material->compute_consistent_tangent_matrix(
        updated_stress, stress, deformation_gradient,
        deformation_gradient_increment, particle.get(), &state_vars, dt);
    // de_check is the reference spatial Truesdell tangent in Mandel notation
    Eigen::Matrix<double, 6, 6> de_check;
    // clang-format off
    de_check <<
      7.811366021892e+07, 5.619508172140e+07, 3.266306792623e+07, 5.314289998501e+07, 3.857849752587e+07, 4.417903733693e+07,
      5.619508172140e+07, 8.801300794722e+07, 3.776090868196e+07, 5.640988154146e+07, 5.301169590643e+07, 3.951304543410e+07,
      3.266306792623e+07, 3.776090868196e+07, 2.355900434848e+07, 2.864822312191e+07, 2.742690058480e+07, 2.426225820963e+07,
      5.314289998501e+07, 5.640988154146e+07, 2.864822312191e+07, 4.951491977808e+07, 3.766756635178e+07, 3.573774179037e+07,
      3.857849752587e+07, 5.301169590643e+07, 2.742690058480e+07, 3.766756635178e+07, 3.581721397511e+07, 2.851402009297e+07,
      4.417903733693e+07, 3.951304543410e+07, 2.426225820963e+07, 3.573774179037e+07, 2.851402009297e+07, 3.010421352527e+07;
    // clang-format on

    // Check cell stiffness matrix
    for (unsigned i = 0; i < de.rows(); ++i)
      for (unsigned j = 0; j < de.cols(); ++j)
        REQUIRE(de(i, j) == Approx(de_check(i, j)).epsilon(Tolerance));
  }

  SECTION(
      "GreenLagrangeHyperElastic check Truesdell tangent by finite "
      "differences") {
    unsigned id = 0;
    auto material =
        Factory<mpm::Material<Dim>, unsigned, const Json&>::instance()->create(
            "GreenLagrangeHyperElastic3D", std::move(id), jmaterial);
    mpm::dense_map state_vars = material->initialise_state_variables();
    mpm::Material<Dim>::Vector6d zero_stress =
        mpm::Material<Dim>::Vector6d::Zero();
    Eigen::Matrix3d F = Eigen::Matrix3d::Identity();
    F << 1.1, 0.15, 0.03, 0.02, 0.95, 0.07, 0.01, 0.04, 1.08;
    const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
    const auto sigma_vec = material->compute_stress(
        zero_stress, F, identity, particle.get(), &state_vars, dt);
    const auto tangent = material->compute_consistent_tangent_matrix(
        sigma_vec, zero_stress, F, identity, particle.get(), &state_vars, dt);
    Eigen::Matrix3d sigma = Eigen::Matrix3d::Zero();
    sigma(0, 0) = sigma_vec(0);
    sigma(1, 1) = sigma_vec(1);
    sigma(2, 2) = sigma_vec(2);
    sigma(0, 1) = sigma(1, 0) = sigma_vec(3);
    sigma(1, 2) = sigma(2, 1) = sigma_vec(4);
    sigma(0, 2) = sigma(2, 0) = sigma_vec(5);

    const double eps = 1.E-6;
    for (unsigned col = 0; col < 6; ++col) {
      Eigen::Matrix3d d = Eigen::Matrix3d::Zero();
      if (col < 3)
        d(col, col) = 1.0;
      else {
        const unsigned a = (col == 3 ? 0 : (col == 4 ? 1 : 0));
        const unsigned b = (col == 3 ? 1 : (col == 4 ? 2 : 2));
        d(a, b) = d(b, a) = 0.5;  // Engineering shear column
      }
      const auto plus = material->compute_stress(
          zero_stress, F, identity + eps * d, particle.get(), &state_vars, dt);
      const auto minus = material->compute_stress(
          zero_stress, F, identity - eps * d, particle.get(), &state_vars, dt);
      Eigen::Matrix3d dsigma = Eigen::Matrix3d::Zero();
      const auto diff = (plus - minus) / (2.0 * eps);
      dsigma(0, 0) = diff(0);
      dsigma(1, 1) = diff(1);
      dsigma(2, 2) = diff(2);
      dsigma(0, 1) = dsigma(1, 0) = diff(3);
      dsigma(1, 2) = dsigma(2, 1) = diff(4);
      dsigma(0, 2) = dsigma(2, 0) = diff(5);
      // Truesdell correction to the directional Cauchy stress derivative
      const Eigen::Matrix3d truesdell =
          dsigma - d * sigma - sigma * d + d.trace() * sigma;
      const auto expected = mpm::math::voigt_form(truesdell, 1.0);
      for (unsigned row = 0; row < 6; ++row)
        REQUIRE(tangent(row, col) == Approx(expected(row)).epsilon(1.E-5));
    }
  }
}
