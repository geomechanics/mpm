//! Constructor with id and coordinates
template <unsigned Tdim>
mpm::PointSpringAndDashpot<Tdim>::PointSpringAndDashpot(Index id,
                                                        const VectorDim& coord)
    : mpm::PointDirichletDirect<Tdim>::PointDirichletDirect(id, coord) {
  this->initialise();
  cell_ = nullptr;
  nodes_.clear();

  std::string logger = "PointSpringAndDashpot" + std::to_string(Tdim) +
                       "d::" + std::to_string(id);
  console_ = std::make_unique<spdlog::logger>(logger, mpm::stdout_sink);
}

//! Constructor with id, coordinates and status
template <unsigned Tdim>
mpm::PointSpringAndDashpot<Tdim>::PointSpringAndDashpot(Index id,
                                                        const VectorDim& coord,
                                                        bool status)
    : mpm::PointDirichletDirect<Tdim>::PointDirichletDirect(id, coord, status) {
  this->initialise();
  cell_ = nullptr;
  nodes_.clear();

  std::string logger = "PointSpringAndDashpot" + std::to_string(Tdim) +
                       "d::" + std::to_string(id);
  console_ = std::make_unique<spdlog::logger>(logger, mpm::stdout_sink);
}

//! Initialise point properties
template <unsigned Tdim>
void mpm::PointSpringAndDashpot<Tdim>::initialise() {
  mpm::PointDirichletDirect<Tdim>::initialise();
  penalty_factor_ = 0.0;
  damping_factor_ = 0.0;
  friction_mu_ = 0.0;
  microslip_ = 0.0;
  gap_ = 0.0;
  slip_displacement_ = 0.0;
  gap_vector_.setZero();
  contact_ = false;
  dt_ = 0.0;
  candidate_valid_ = false;
  candidate_pid_ = 0;
  candidate_gap_ = 0.0;
  candidate_velocity_.setZero();
  release_gap_.clear();
}

//! Assign point properties from JSON configuration
template <unsigned Tdim>
void mpm::PointSpringAndDashpot<Tdim>::assign_properties(
    const std::map<std::string, double>& scalar_properties,
    const std::map<std::string, std::vector<double>>& vector_properties) {
  // Normal spring stiffness
  if (scalar_properties.count("penalty_factor"))
    penalty_factor_ = scalar_properties.at("penalty_factor");
  if (scalar_properties.count("stiffness_factor"))
    penalty_factor_ = scalar_properties.at("stiffness_factor");

  // Normal viscous dashpot damping coefficient
  if (scalar_properties.count("damping_factor"))
    damping_factor_ = scalar_properties.at("damping_factor");

  // Coulomb friction coefficient
  if (scalar_properties.count("friction_mu"))
    friction_mu_ = scalar_properties.at("friction_mu");

  // Velocity threshold for smoothed Coulomb friction
  if (scalar_properties.count("microslip"))
    microslip_ = scalar_properties.at("microslip");

  // Unilateral contact flag (1 = unilateral releasing contact, 0 = bilateral)
  if (scalar_properties.count("contact"))
    contact_ = static_cast<bool>(scalar_properties.at("contact"));

  // Directional constraint flags (used when contact_ == false)
  if (vector_properties.count("constraint_flags")) {
    const auto& flags = vector_properties.at("constraint_flags");
    for (unsigned i = 0; i < Tdim; ++i)
      constraint_flags_(i) = static_cast<int>(flags[i]);
  }
}

//! Reinitialise point properties and cache dt at each step
template <unsigned Tdim>
void mpm::PointSpringAndDashpot<Tdim>::initialise_properties(double dt) {
  mpm::PointDirichletDirect<Tdim>::initialise_properties(dt);
  dt_ = dt;
  candidate_valid_ = false;
  candidate_pid_ = 0;
  candidate_gap_ = 0.0;
  candidate_velocity_.setZero();
}

//! Assign point velocity constraints without overwriting grid node velocities
template <unsigned Tdim>
void mpm::PointSpringAndDashpot<Tdim>::assign_velocity_constraints(
    unsigned dir, double velocity) {
  this->imposed_velocity_(dir) = velocity;
}

//! Offer a nearby material point as a contact candidate for this step
template <unsigned Tdim>
void mpm::PointSpringAndDashpot<Tdim>::update_particle_candidate(
    Index pid, const VectorDim& pos, const VectorDim& vel, double volume) {
  if (!contact_ || volume <= 0.0) return;

  // Equivalent sphere
  const double r_p = (Tdim == 2) ? std::sqrt(volume / M_PI)
                                 : std::cbrt(3.0 * volume / (4.0 * M_PI));

  const VectorDim d = pos - coordinates_;
  const double d_n = d.dot(normal_);
  const double d_t = (d - d_n * normal_).norm();

  // Patch radius
  const double r_b = (Tdim == 2) ? 0.5 * area_ : std::sqrt(area_ / M_PI);

  // Footprint window and back-face filter
  if (d_t > r_p + r_b || d_n < -2.0 * r_p) {
    release_gap_.erase(pid);
    return;
  }

  // Patch gap with overhang cap
  double r_eff = r_p;
  if (d_t > r_b) {
    const double overhang = d_t - r_b;
    r_eff = std::sqrt(std::max(0.0, r_p * r_p - overhang * overhang));
  }
  const double g = d_n - r_eff;
  if (g >= 0.0) {
    release_gap_.erase(pid);
  }
  if (!candidate_valid_ || g < candidate_gap_) {
    candidate_valid_ = true;
    candidate_pid_ = pid;
    candidate_gap_ = g;
    candidate_velocity_ = vel;
  }
}

//! Map spring-and-dashpot boundary force to background grid nodes
template <unsigned Tdim>
void mpm::PointSpringAndDashpot<Tdim>::map_boundary_force(unsigned phase) {
  if (dt_ <= 0.0) return;

  // 1. Interpolate continuum velocity and active mass from background grid
  // nodes
  VectorDim field_velocity = VectorDim::Zero();
  double active_mass = 0.0;
  for (unsigned i = 0; i < nodes_.size(); ++i) {
    if (shapefn_[i] > std::numeric_limits<double>::epsilon()) {
      field_velocity.noalias() += shapefn_[i] * nodes_[i]->velocity(phase);
      active_mass += shapefn_[i] * nodes_[i]->mass(phase);
    }
  }

  // Early return only if there is neither grid mass nor a contact candidate.
  // A bilateral point (contact_ == false) with no mass still returns, as
  // before.
  if (active_mass <= 1.0e-15 && !(contact_ && candidate_valid_)) {
    gap_ = 0.0;
    slip_displacement_ = 0.0;
    gap_vector_.setZero();
    release_gap_.clear();
    return;
  }

  if (contact_) {
    if (!candidate_valid_) {
      gap_ = 0.0;
      slip_displacement_ = 0.0;
      release_gap_.clear();
      return;
    }
    gap_ = candidate_gap_;
    if (gap_ >= 0.0) {
      slip_displacement_ = 0.0;
      release_gap_.erase(candidate_pid_);
      return;
    }

    // Relative velocity, normal gap rate, and tangential slip velocity
    const VectorDim v_rel = candidate_velocity_ - imposed_velocity_;
    const double gap_dot = v_rel.dot(normal_);
    const VectorDim v_T = v_rel - gap_dot * normal_;
    const double v_T_norm = v_T.norm();

    // Per-particle hysteretic release check (Schwager & Poschel 2007; Chandra
    // et al. Eq. 2):
    // 1. If compressing (gap_dot < 0), clear any prior release state for this
    // particle.
    // 2. If previously released at g_rel, stay released (p_n = 0) ONLY while
    // the particle
    //    continues rebounding outward (gap_ >= g_rel). If pushed deeper (gap_ <
    //    g_rel), re-engage!
    auto it = release_gap_.find(candidate_pid_);
    if (gap_dot < 0.0 || (it != release_gap_.end() && gap_ < it->second)) {
      if (it != release_gap_.end()) release_gap_.erase(it);
      it = release_gap_.end();
    }

    const double elastic = -penalty_factor_ * gap_;
    // Apply full compression dashpot (gap_dot < 0); during rebound (gap_dot >
    // 0), only apply unloading dashpot when normal rebound dominates tangential
    // wall sliding so sliding particles on discrete wall patches never lose
    // normal wall support.
    const bool is_rebounding_off_wall =
        (gap_dot >= 0.0) && (gap_dot > 0.25 * v_T_norm);
    const double viscous = (gap_dot < 0.0 || is_rebounding_off_wall)
                               ? -damping_factor_ * gap_dot
                               : 0.0;

    double p_n = 0.0;
    if (it == release_gap_.end()) {
      if (elastic + viscous <= 0.0) {
        release_gap_[candidate_pid_] = gap_;
        p_n = 0.0;
      } else {
        p_n = elastic + viscous;
      }
    }
    VectorDim total_traction = p_n * normal_;

    // Friction
    if (friction_mu_ > std::numeric_limits<double>::epsilon() && p_n > 0.0 &&
        v_T_norm > std::numeric_limits<double>::epsilon()) {
      double m = 1.0;
      if (microslip_ > std::numeric_limits<double>::epsilon() &&
          v_T_norm < microslip_) {
        const double s = v_T_norm / microslip_;
        m = -s * s + 2.0 * s;
      }
      total_traction.noalias() -= m * friction_mu_ * p_n * (v_T / v_T_norm);
    }

    // Map to grid with the boundary point's shape functions
    for (unsigned i = 0; i < nodes_.size(); ++i) {
      if (shapefn_[i] > std::numeric_limits<double>::epsilon()) {
        nodes_[i]->update_external_force(true, phase,
                                         shapefn_[i] * area_ * total_traction);
      }
    }
  } else {
    // Apply spring-and-dashpot along constrained Cartesian directions
    const VectorDim rel_vel = field_velocity - imposed_velocity_;
    gap_vector_.noalias() += rel_vel * dt_;
    VectorDim total_traction = VectorDim::Zero();
    for (unsigned j = 0; j < Tdim; ++j) {
      if (constraint_flags_(j) != 0) {
        total_traction(j) =
            -penalty_factor_ * gap_vector_(j) - damping_factor_ * rel_vel(j);
      }
    }

    for (unsigned i = 0; i < nodes_.size(); ++i) {
      if (shapefn_[i] > std::numeric_limits<double>::epsilon()) {
        nodes_[i]->update_external_force(true, phase,
                                         shapefn_[i] * area_ * total_traction);
      }
    }
  }
}

//! Compute size of serialized point data
template <unsigned Tdim>
int mpm::PointSpringAndDashpot<Tdim>::compute_pack_size() const {
  int total_size = mpm::PointDirichletDirect<Tdim>::compute_pack_size();
  int partial_size;
#ifdef USE_MPI
  // penalty_factor_, damping_factor_, friction_mu_, microslip_, gap_,
  // slip_displacement_
  MPI_Pack_size(6, MPI_DOUBLE, MPI_COMM_WORLD, &partial_size);
  total_size += partial_size;

  // gap_vector_
  MPI_Pack_size(Tdim, MPI_DOUBLE, MPI_COMM_WORLD, &partial_size);
  total_size += partial_size;

  // contact_
  MPI_Pack_size(1, MPI_C_BOOL, MPI_COMM_WORLD, &partial_size);
  total_size += partial_size;
#endif
  return total_size;
}

//! Serialize point data
template <unsigned Tdim>
std::vector<uint8_t> mpm::PointSpringAndDashpot<Tdim>::serialize() {
  if (pack_size_ == 0) pack_size_ = compute_pack_size();
  std::vector<uint8_t> data;
  data.resize(pack_size_);
  uint8_t* data_ptr = &data[0];
  int position = 0;

#ifdef USE_MPI
  // Type
  int type = PointType.at(this->type());
  MPI_Pack(&type, 1, MPI_INT, data_ptr, data.size(), &position, MPI_COMM_WORLD);

  // ID
  MPI_Pack(&id_, 1, MPI_UNSIGNED_LONG_LONG, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);
  // Area
  MPI_Pack(&area_, 1, MPI_DOUBLE, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);

  // Coordinates
  MPI_Pack(coordinates_.data(), Tdim, MPI_DOUBLE, data_ptr, data.size(),
           &position, MPI_COMM_WORLD);

  // Displacement
  MPI_Pack(displacement_.data(), Tdim, MPI_DOUBLE, data_ptr, data.size(),
           &position, MPI_COMM_WORLD);

  // Normal vector
  MPI_Pack(normal_.data(), Tdim, MPI_DOUBLE, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);

  // Cell id
  MPI_Pack(&cell_id_, 1, MPI_UNSIGNED_LONG_LONG, data_ptr, data.size(),
           &position, MPI_COMM_WORLD);

  // Status
  MPI_Pack(&status_, 1, MPI_C_BOOL, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);

  // Constraint flags
  MPI_Pack(constraint_flags_.data(), Tdim, MPI_INT, data_ptr, data.size(),
           &position, MPI_COMM_WORLD);

  // Spring-dashpot and friction parameters
  MPI_Pack(&penalty_factor_, 1, MPI_DOUBLE, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);
  MPI_Pack(&damping_factor_, 1, MPI_DOUBLE, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);
  MPI_Pack(&friction_mu_, 1, MPI_DOUBLE, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);
  MPI_Pack(&microslip_, 1, MPI_DOUBLE, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);
  MPI_Pack(&gap_, 1, MPI_DOUBLE, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);
  MPI_Pack(&slip_displacement_, 1, MPI_DOUBLE, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);
  MPI_Pack(gap_vector_.data(), Tdim, MPI_DOUBLE, data_ptr, data.size(),
           &position, MPI_COMM_WORLD);

  // Contact
  MPI_Pack(&contact_, 1, MPI_C_BOOL, data_ptr, data.size(), &position,
           MPI_COMM_WORLD);
#endif
  return data;
}

//! Deserialize point data
template <unsigned Tdim>
void mpm::PointSpringAndDashpot<Tdim>::deserialize(
    const std::vector<uint8_t>& data) {
  uint8_t* data_ptr = const_cast<uint8_t*>(&data[0]);
  int position = 0;

#ifdef USE_MPI
  // Type
  int type;
  MPI_Unpack(data_ptr, data.size(), &position, &type, 1, MPI_INT,
             MPI_COMM_WORLD);
  assert(type == PointType.at(this->type()));

  // ID
  MPI_Unpack(data_ptr, data.size(), &position, &id_, 1, MPI_UNSIGNED_LONG_LONG,
             MPI_COMM_WORLD);
  // Area
  MPI_Unpack(data_ptr, data.size(), &position, &area_, 1, MPI_DOUBLE,
             MPI_COMM_WORLD);

  // Coordinates
  MPI_Unpack(data_ptr, data.size(), &position, coordinates_.data(), Tdim,
             MPI_DOUBLE, MPI_COMM_WORLD);

  // Displacement
  MPI_Unpack(data_ptr, data.size(), &position, displacement_.data(), Tdim,
             MPI_DOUBLE, MPI_COMM_WORLD);

  // Normal vector
  MPI_Unpack(data_ptr, data.size(), &position, normal_.data(), Tdim, MPI_DOUBLE,
             MPI_COMM_WORLD);

  // Cell id
  MPI_Unpack(data_ptr, data.size(), &position, &cell_id_, 1,
             MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
  // Status
  MPI_Unpack(data_ptr, data.size(), &position, &status_, 1, MPI_C_BOOL,
             MPI_COMM_WORLD);

  // Constraint flags
  MPI_Unpack(data_ptr, data.size(), &position, constraint_flags_.data(), Tdim,
             MPI_INT, MPI_COMM_WORLD);

  // Spring-dashpot and friction parameters
  MPI_Unpack(data_ptr, data.size(), &position, &penalty_factor_, 1, MPI_DOUBLE,
             MPI_COMM_WORLD);
  MPI_Unpack(data_ptr, data.size(), &position, &damping_factor_, 1, MPI_DOUBLE,
             MPI_COMM_WORLD);
  MPI_Unpack(data_ptr, data.size(), &position, &friction_mu_, 1, MPI_DOUBLE,
             MPI_COMM_WORLD);
  MPI_Unpack(data_ptr, data.size(), &position, &microslip_, 1, MPI_DOUBLE,
             MPI_COMM_WORLD);
  MPI_Unpack(data_ptr, data.size(), &position, &gap_, 1, MPI_DOUBLE,
             MPI_COMM_WORLD);
  MPI_Unpack(data_ptr, data.size(), &position, &slip_displacement_, 1,
             MPI_DOUBLE, MPI_COMM_WORLD);
  MPI_Unpack(data_ptr, data.size(), &position, gap_vector_.data(), Tdim,
             MPI_DOUBLE, MPI_COMM_WORLD);

  // Contact
  MPI_Unpack(data_ptr, data.size(), &position, &contact_, 1, MPI_C_BOOL,
             MPI_COMM_WORLD);
#endif
}