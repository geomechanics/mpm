#include <cmath>
#include <vector>

#include "catch.hpp"

//! Alias for JSON
#include "json.hpp"
using Json = nlohmann::json;

#include "mpm_explicit.h"
#include "write_mesh_particles.h"

// Check damping initialisation
TEST_CASE("MPM damping initialisation is checked", "[MPM][2D][damping]") {
  // Dimension
  const unsigned Dim = 2;
  // Tolerance
  const double Tolerance = 1.E-6;

  // Write JSON file (default Cundall damping; overwritten in each section)
  const std::string fname = "mpm-damping";
  REQUIRE(mpm_test::write_json(Dim, false, "MPMExplicit2D", "usf", fname) ==
          true);

  // Assign argc and argv to input arguments of MPM
  int argc = 5;
  // clang-format off
  char* argv[] = {(char*)"./mpm",
                  (char*)"-f",  (char*)"./",
                  (char*)"-i",  (char*)"mpm-damping-2d.json"};
  // clang-format on

  auto io = std::make_unique<mpm::IO>(argc, argv);
  auto mpm = std::make_unique<mpm::MPMExplicit<Dim>>(std::move(io));

  SECTION("Damping Type: Cundall") {
    SECTION("Valid Inputs") {
      // Check initialisation
      REQUIRE(mpm->initialise_damping(
                  {{"type", "Cundall"}, {"damping_factor", 0.02}}) == true);
      // Check damping type assignment
      REQUIRE(mpm->damping_type() == mpm::Damping::Cundall);
      // Check damping factor assignment
      REQUIRE(mpm->damping_factor() == Approx(0.02).epsilon(Tolerance));
    }

    SECTION("Invalid Inputs") {
      // Check initialisation with no damping_factor input
      REQUIRE(mpm->initialise_damping({{"type", "Cundall"}}) == false);
      // Check damping type assignment
      REQUIRE(mpm->damping_type() == mpm::Damping::None);
      // Check damping factor assignment
      REQUIRE(mpm->damping_factor() == Approx(0.0).epsilon(Tolerance));
    }
  }

  SECTION("Damping Type: Rayleigh") {
    SECTION("Valid Inputs: Single Frequency") {
      // Central frequency pathway
      // Check initialisation
      REQUIRE(mpm->initialise_damping({{"type", "Rayleigh"},
                                       {"frequencies", {3.0}},
                                       {"damping_ratios", {0.1}}}) == true);
      // Check damping type assignment
      REQUIRE(mpm->damping_type() == mpm::Damping::Rayleigh);

      // Check rayleigh coefficient calculation
      auto coefficients = mpm->rayleigh_coefficients();
      REQUIRE(coefficients.first == Approx(1.884956).epsilon(Tolerance));
      REQUIRE(coefficients.second == Approx(0.00530516).epsilon(Tolerance));

      // Check that minimum is near the target damping ratio
      REQUIRE(std::sqrt(coefficients.first / coefficients.second) ==
              Approx(2. * M_PI * 3.0).epsilon(Tolerance));
      REQUIRE(std::sqrt(coefficients.first * coefficients.second) ==
              Approx(0.1).epsilon(Tolerance));
    }
    SECTION("Valid Input: Two Frequencies") {
      // Check initialisation with matching list lengths
      REQUIRE(mpm->initialise_damping({{"type", "Rayleigh"},
                                       {"frequencies", {1.0, 10.0}},
                                       {"damping_ratios", {0.05, 0.05}}}) ==
              true);
      auto coefficients = mpm->rayleigh_coefficients();
      REQUIRE(coefficients.first == Approx(0.571199).epsilon(Tolerance));
      REQUIRE(coefficients.second == Approx(0.00144686).epsilon(Tolerance));
    }

    SECTION("Invalid Inputs") {
      const std::vector<Json> invalid_inputs = {
          // No frequency keys
          {{"type", "Rayleigh"}},
          // Zero frequency
          {{"type", "Rayleigh"},
           {"frequencies", {0.0}},
           {"damping_ratios", {0.05}}},
          // Type double frequencies input
          {{"type", "Rayleigh"},
           {"frequencies", 3.0},
           {"damping_ratios", {0.05}}},
          // Type double damping_ratios input
          {{"type", "Rayleigh"},
           {"frequencies", {3.0}},
           {"damping_ratios", 0.05}},
          // Negative damping ratio
          {{"type", "Rayleigh"},
           {"frequencies", {3.0}},
           {"damping_ratios", {-0.05}}},
          // Empty lists provided
          {{"type", "Rayleigh"}, {"frequencies", {}}, {"damping_ratios", {}}},
          // Repeated frequencies
          {{"type", "Rayleigh"},
           {"frequencies", {3.0, 3.0}},
           {"damping_ratios", {0.05, 0.1}}},
          // More than two frequencies
          {{"type", "Rayleigh"},
           {"frequencies", {1.0, 2.0, 3.0}},
           {"damping_ratios", {0.05, 0.05, 0.05}}},
          // More damping ratios than frequencies
          {{"type", "Rayleigh"},
           {"frequencies", {1.0}},
           {"damping_ratios", {0.05, 0.1}}},
          // Negative alpha
          {{"type", "Rayleigh"},
           {"frequencies", {1.0, 2.0}},
           {"damping_ratios", {0.05, 0.20}}},
          // Negative beta
          {{"type", "Rayleigh"},
           {"frequencies", {1.0, 2.0}},
           {"damping_ratios", {0.2, 0.05}}}};

      for (const auto& input : invalid_inputs) {
        // Start from a valid Rayleigh state
        REQUIRE(mpm->initialise_damping({{"type", "Rayleigh"},
                                         {"frequencies", {3.0}},
                                         {"damping_ratios", {0.1}}}) == true);
        REQUIRE(mpm->damping_type() == mpm::Damping::Rayleigh);

        INFO(input.dump());
        REQUIRE(mpm->initialise_damping(input) == false);
        REQUIRE(mpm->damping_type() == mpm::Damping::None);
        auto coefficients = mpm->rayleigh_coefficients();
        REQUIRE(coefficients.first == Approx(0.).margin(1.E-15));
        REQUIRE(coefficients.second == Approx(0.).margin(1.E-15));
      }
    }
  }
  SECTION("Damping Type: Invalid") {
    // Throw if damping type is undefined
    REQUIRE(mpm->initialise_damping(
                {{"type", "Random"}, {"damping_factor", 0.0}}) == false);
    // Check damping type assignment
    REQUIRE(mpm->damping_type() == mpm::Damping::None);
    // Check damping factor assignment
    REQUIRE(mpm->damping_factor() == Approx(0.0).epsilon(Tolerance));
    // Check Rayleigh Damping coefficients
    auto coefficients = mpm->rayleigh_coefficients();
    REQUIRE(coefficients.first == Approx(0.).margin(1.E-15));
    REQUIRE(coefficients.second == Approx(0.).margin(1.E-15));
  }
}
