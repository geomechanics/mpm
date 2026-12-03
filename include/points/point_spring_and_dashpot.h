#ifndef MPM_POINT_SPRING_AND_DASHPOT_H_
#define MPM_POINT_SPRING_AND_DASHPOT_H_

// MPI
#ifdef USE_MPI
#include "mpi.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "point_dirichlet_direct.h"

namespace mpm {

//! Point class to impose nonconforming boundary and contact conditions
//! using a linear penalty spring and viscous dashpot in explicit MPM
//! \tparam Tdim Dimension
template <unsigned Tdim>
class PointSpringAndDashpot : public PointDirichletDirect<Tdim> {
 public:
  //! Define a vector of size dimension
  using VectorDim = Eigen::Matrix<double, Tdim, 1>;

  //! Constructor with id and coordinates
  //! \param[in] id Point id
  //! \param[in] coord Coordinates of the point
  PointSpringAndDashpot(Index id, const VectorDim& coord);

  //! Constructor with id, coordinates and status
  //! \param[in] id Point id
  //! \param[in] coord Coordinates of the point
  //! \param[in] status Point status (active / inactive)
  PointSpringAndDashpot(Index id, const VectorDim& coord, bool status);

  //! Destructor
  ~PointSpringAndDashpot() override{};

  //! Delete copy constructor
  PointSpringAndDashpot(const PointSpringAndDashpot<Tdim>&) = delete;

  //! Delete assignment operator
  PointSpringAndDashpot& operator=(const PointSpringAndDashpot<Tdim>&) = delete;

  //! Initialise properties
  void initialise() override;

  //! Reinitialise point properties at each time step (captures dt)
  //! \param[in] dt Time step size
  void initialise_properties(double dt) override;

  //! Assign point velocity constraints
  //! \param[in] dir Direction of point velocity constraint
  //! \param[in] velocity Applied point velocity constraint
  void assign_velocity_constraints(unsigned dir, double velocity) override;

  //! Assign point properties from JSON
  //! \param[in] scalar_properties Map of scalar properties
  //! \param[in] vector_properties Map of vector properties
  void assign_properties(const std::map<std::string, double>& scalar_properties,
                         const std::map<std::string, std::vector<double>>&
                             vector_properties) override;

  //! Map spring-and-dashpot boundary contact force to nodes
  //! \param[in] phase Index corresponding to the phase
  void map_boundary_force(unsigned phase) override;

  //! Offer a nearby material point as a contact candidate for this step
  //! \param[in] pid Material point id
  //! \param[in] pos Material point coordinates
  //! \param[in] vel Material point velocity
  //! \param[in] volume Material point volume
  void update_particle_candidate(Index pid, const VectorDim& pos,
                                 const VectorDim& vel, double volume) override;

  //! Serialize point data for MPI
  //! \retval buffer Serialized buffer data
  std::vector<uint8_t> serialize() override;

  //! Deserialize point data for MPI
  //! \param[in] buffer Serialized buffer data
  void deserialize(const std::vector<uint8_t>& buffer) override;

  //! Type of point
  std::string type() const override {
    return (Tdim == 2) ? "POINT2DSPRINGDASHPOT" : "POINT3DSPRINGDASHPOT";
  }

 protected:
  //! Compute pack size
  //! \retval pack size of serialized object
  int compute_pack_size() const override;

 protected:
  //! point id
  using PointBase<Tdim>::id_;
  //! coordinates
  using PointBase<Tdim>::coordinates_;
  //! Status
  using PointBase<Tdim>::status_;
  //! Cell
  using PointBase<Tdim>::cell_;
  //! Cell id
  using PointBase<Tdim>::cell_id_;
  //! Nodes
  using PointBase<Tdim>::nodes_;
  //! Shape functions
  using PointBase<Tdim>::shapefn_;
  //! Displacement
  using PointBase<Tdim>::displacement_;
  //! Area
  using PointBase<Tdim>::area_;
  //! Normal vector
  using PointBase<Tdim>::normal_;
  //! Pack size
  using PointBase<Tdim>::pack_size_;

  //! Imposed displacement
  using PointDirichletDirect<Tdim>::imposed_displacement_;
  //! Imposed velocity
  using PointDirichletDirect<Tdim>::imposed_velocity_;
  //! Imposed acceleration
  using PointDirichletDirect<Tdim>::imposed_acceleration_;
  //! Constraint flags: 1 = constrained, 0 = unconstrained, per direction
  using PointDirichletDirect<Tdim>::constraint_flags_;

  //! Normal penalty spring stiffness factor
  double penalty_factor_{0.0};
  //! Normal viscous dashpot damping factor
  double damping_factor_{0.0};
  //! Coulomb friction coefficient
  double friction_mu_{0.0};
  //! Velocity threshold for smoothed Coulomb friction
  double microslip_{0.0};
  //! Current normal gap (g)
  double gap_{0.0};
  //! Accumulated tangential slip magnitude
  double slip_displacement_{0.0};
  //! Accumulated vector gap for bilateral (non-contact) mode
  VectorDim gap_vector_;
  //! Unilateral releasing contact flag
  bool contact_{false};
  //! Cached time step size
  double dt_{0.0};
  //! Per-step contact candidate (lowest surface above this point)
  bool candidate_valid_{false};
  Index candidate_pid_{0};
  double candidate_gap_{0.0};
  VectorDim candidate_velocity_;
  //! Per-particle hysteretic release gap memory (pid -> gap at t_c^ve release)
  std::map<Index, double> release_gap_;
  //! Logger
  std::unique_ptr<spdlog::logger> console_;

};  // PointSpringAndDashpot class
}  // namespace mpm

#include "point_spring_and_dashpot.tcc"

#endif  // MPM_POINT_SPRING_AND_DASHPOT_H_