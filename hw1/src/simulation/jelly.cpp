#include "jelly.h"

#include "Eigen/Dense"

#include <iostream>
#include "../util/helper.h"
namespace simulation {
constexpr float g_cdK = 2500.0f;
constexpr float g_cdD = 50.0f;

Jelly::Jelly()
    : particleNumPerEdge(10),
      jellyLength(2.0),
      initialPosition(Eigen::Vector3f(0.0, 0.0, 0.0)),
      springCoefStruct(g_cdK),
      springCoefShear(g_cdK),
      springCoefBending(g_cdK),
      damperCoefStruct(g_cdD),
      damperCoefShear(g_cdD),
      damperCoefBending(g_cdD) {
    particleNumPerFace = particleNumPerEdge * particleNumPerEdge;
    initializeParticle();
    initializeSpring();
}

Jelly::Jelly(const Eigen::Vector3f &a_kInitPos, const float jellyLength, const int numAtEdge, const float dSpringCoef,
             const float dDamperCoef)
    : particleNumPerEdge(numAtEdge),
      jellyLength(jellyLength),
      initialPosition(a_kInitPos),
      springCoefStruct(dSpringCoef),
      springCoefShear(dSpringCoef),
      springCoefBending(dSpringCoef),
      damperCoefStruct(dDamperCoef),
      damperCoefShear(dDamperCoef),
      damperCoefBending(dDamperCoef) {
    particleNumPerFace = numAtEdge * numAtEdge;
    initializeParticle();
    initializeSpring();
}

int Jelly::getParticleNum() const { return static_cast<int>(particles.size()); }

int Jelly::getSpringNum() const { return static_cast<int>(springs.size()); }

int Jelly::getNumAtEdge() const { return particleNumPerEdge; }

unsigned int Jelly::getPointMap(const int a_ciSide, const int a_ciI, const int a_ciJ) {
    int r = -1;

    switch (a_ciSide) {
        case 1:  // [a_ciI][a_ciJ][0] bottom face
            r = particleNumPerFace * a_ciI + particleNumPerEdge * a_ciJ;
            break;
        case 6:  // [a_ciI][a_ciJ][9] top face
            r = particleNumPerFace * a_ciI + particleNumPerEdge * a_ciJ + particleNumPerEdge - 1;
            break;
        case 2:  // [a_ciI][0][a_ciJ] front face
            r = particleNumPerFace * a_ciI + a_ciJ;
            break;
        case 5:  // [a_ciI][9][a_ciJ] back face
            r = particleNumPerFace * a_ciI + particleNumPerEdge * (particleNumPerEdge - 1) + a_ciJ;
            break;
        case 3:  // [0][a_ciI][a_ciJ] left face
            r = particleNumPerEdge * a_ciI + a_ciJ;
            break;
        case 4:  // [9][a_ciI][a_ciJ] ra_ciIght face
            r = particleNumPerFace * (particleNumPerEdge - 1) + particleNumPerEdge * a_ciI + a_ciJ;
            break;
    }

    return r;
}

Particle &Jelly::getParticle(int particleIdx) { return particles[particleIdx]; }

std::vector<Particle> *Jelly::getParticlePointer() { return &particles; }

Spring &Jelly::getSpring(int springIdx) { return springs[springIdx]; }

void Jelly::setSpringCoef(const float springCoef, const Spring::SpringType springType) {
    if (springType == Spring::SpringType::STRUCT) {
        springCoefStruct = springCoef;
        updateSpringCoef(springCoef, Spring::SpringType::STRUCT);
    } else if (springType == Spring::SpringType::SHEAR) {
        springCoefShear = springCoef;
        updateSpringCoef(springCoef, Spring::SpringType::SHEAR);
    } else if (springType == Spring::SpringType::BENDING) {
        springCoefBending = springCoef;
        updateSpringCoef(springCoef, Spring::SpringType::BENDING);
    }
}

void Jelly::setDamperCoef(const float damperCoef, const Spring::SpringType springType) {
    if (springType == Spring::SpringType::STRUCT) {
        damperCoefStruct = damperCoef;
        updateDamperCoef(damperCoef, Spring::SpringType::STRUCT);
    } else if (springType == Spring::SpringType::SHEAR) {
        damperCoefShear = damperCoef;
        updateDamperCoef(damperCoef, Spring::SpringType::SHEAR);
    } else if (springType == Spring::SpringType::BENDING) {
        damperCoefBending = damperCoef;
        updateDamperCoef(damperCoef, Spring::SpringType::BENDING);
    }
}

void Jelly::resetJelly(const Eigen::Vector3f &offset, const float &rotate) {
    float dTheta = util::radians(rotate);  //  change angle from degree to
                                           //  radian

    for (unsigned int uiI = 0; uiI < particles.size(); uiI++) {
        int i = uiI / particleNumPerFace;
        int j = (uiI / particleNumPerEdge) % particleNumPerEdge;
        int k = uiI % particleNumPerEdge;
        float offset_x = (float)((i - particleNumPerEdge / 2) * jellyLength / (particleNumPerEdge - 1));
        float offset_y = (float)((j - particleNumPerEdge / 2) * jellyLength / (particleNumPerEdge - 1));
        float offset_z = (float)((k - particleNumPerEdge / 2) * jellyLength / (particleNumPerEdge - 1));

        Eigen::Vector3f RotateVec(offset_x, offset_y,
                                  offset_z);  //  vector from center of cube to the particle

        Eigen::AngleAxis<float> rotation(dTheta, Eigen::Vector3f(1.0f, 0.0f, 1.0f).normalized());

        RotateVec = rotation * RotateVec;

        particles[uiI].setPosition(initialPosition + offset + RotateVec);
        particles[uiI].setForce(Eigen::Vector3f::Zero());
        particles[uiI].setVelocity(Eigen::Vector3f::Zero());
    }
}

void Jelly::addForceField(const Eigen::Vector3f &force) {
    for (unsigned int uiI = 0; uiI < particles.size(); uiI++) {
        particles[uiI].setAcceleration(force);
    }
}

void Jelly::computeInternalForce() {
    // TODO#2-3: Compute the internal force (including spring force and damper force) for each spring.
    //   1. Read the start-particle and end-particle index from spring.
    //   2. Use `getPosition()` to get particle i's position and use `getVelocity()` get particle i's velocity.
    //   3. Call `computeSpringForce` and `computeDamperForce` to compute spring force and damper force.
    //   4. Compute net internal force and call `addForce` to apply the force onto particles.
    // Note:
    //   1. Direction of the force.
    // Hint:
    //   1. Use a.norm() to get length of a.
    //   2. Use a.normalize() to normalize a inplace.
    //          a.normalized() will create a new vector.
    //   3. Use a.dot(b) to get dot product of a and b.

    // itearate all springs
    for (size_t i = 0; i < springs.size(); i++) {
        // get start and end particle index
        int particleA = springs[i].getSpringStartID();
        int particleB = springs[i].getSpringEndID();

        Eigen::Vector3f posA = particles[particleA].getPosition();
        Eigen::Vector3f posB = particles[particleB].getPosition();
        Eigen::Vector3f velA = particles[particleA].getVelocity();
        Eigen::Vector3f velB = particles[particleB].getVelocity();

        // spring force
        Eigen::Vector3f springForce =
            computeSpringForce(posA, posB, springs[i].getSpringCoef(), springs[i].getSpringRestLength());

        // damper force
        Eigen::Vector3f damperForce = computeDamperForce(posA, posB, velA, velB, springs[i].getDamperCoef());

        // total internal force
        Eigen::Vector3f totalForce = springForce + damperForce;

        // calculate force for b, a is opposite
        particles[particleA].addForce(-totalForce);
        particles[particleB].addForce(totalForce);
    }

}

Eigen::Vector3f Jelly::computeSpringForce(const Eigen::Vector3f &positionA, const Eigen::Vector3f &positionB,
                                          const float springCoef, const float restLength) {
    // TODO#2-1: Compute spring force given the two positions of the spring.
    //   1. Review "particles.pptx" from p.9 - p.13
    //   2. The sample below just set spring force to zero

    // direction unit vector
    Eigen::Vector3f displacement = positionB - positionA;
    float currentLength = displacement.norm();
    Eigen::Vector3f direction = displacement.normalized();

    // F_spring = -k_s * (currentLength - restLength) * direction
    float forceMagnitude = -springCoef * (currentLength - restLength);
    Eigen::Vector3f springForce = forceMagnitude * direction;

    return springForce;
}

Eigen::Vector3f Jelly::computeDamperForce(const Eigen::Vector3f &positionA, const Eigen::Vector3f &positionB,
                                          const Eigen::Vector3f &velocityA, const Eigen::Vector3f &velocityB,
                                          const float damperCoef) {
    // TODO#2-2: Compute damper force given the two positions and the two velocities of the spring.
    //   1. Review "particles.pptx" from p.9 - p.13
    //   2. The sample below just set damper force to zero

    // direction unit vector
    Eigen::Vector3f displacement = positionB - positionA;
    float currentLength = displacement.norm();
    Eigen::Vector3f direction = displacement.normalized();

    // calculate relative velocity dot direction
    Eigen::Vector3f relativeVelocity = velocityB - velocityA;
    float velAlongLine = relativeVelocity.dot(direction);

    // F_damper = -k_d * (velAlongLine) * direction
    float forceMagnitude = -damperCoef * velAlongLine;
    Eigen::Vector3f damperForce = forceMagnitude * direction;

    return damperForce;
}

void Jelly::initializeParticle() {
    for (int i = 0; i < particleNumPerEdge; i++) {
        for (int j = 0; j < particleNumPerEdge; j++) {
            for (int k = 0; k < particleNumPerEdge; k++) {
                Particle Particle;
                float offset_x = (float)((i - particleNumPerEdge / 2) * jellyLength / (particleNumPerEdge - 1));
                float offset_y = (float)((j - particleNumPerEdge / 2) * jellyLength / (particleNumPerEdge - 1));
                float offset_z = (float)((k - particleNumPerEdge / 2) * jellyLength / (particleNumPerEdge - 1));
                Particle.setPosition(Eigen::Vector3f(initialPosition(0) + offset_x, initialPosition(1) + offset_y,
                                                     initialPosition(2) + offset_z));
                particles.push_back(Particle);
            }
        }
    }
}

void Jelly::initializeSpring() {
    // TODO#1: Connect particles with springs.
    //   1. Consider the type of springs and compute indices of particles which the spring connect to.
    //   2. Compute rest spring length using particle positions.
    //   2. Iterate the particles. Push spring objects into `springs` vector
    // Note:
    //   1. The particles index can be computed in a similar way as below:
    //   ===============================================
    //   0 1 2 3 ... particlesPerEdge
    //   particlesPerEdge + 1 ....
    //   ... ... particlesPerEdge * particlesPerEdge - 1
    //   ===============================================
    // Here is a simple example which connects the structrual springs along z-axis.

    // struct
    // connect x, y, z axis
    float structualLength = (particles[0].getPosition() - particles[1].getPosition()).norm();
    for (int i = 0; i < particleNumPerEdge; i++) {
        for (int j = 0; j < particleNumPerEdge; j++) {
            for (int k = 0; k < particleNumPerEdge; k++) {
                int idx = i * particleNumPerFace + j * particleNumPerEdge + k;

                // X axis (i -> i+1)
                if (i + 1 < particleNumPerEdge) {
                    int neighbor = (i + 1) * particleNumPerFace + j * particleNumPerEdge + k;
                    springs.push_back(Spring(idx, neighbor, structualLength, springCoefStruct, 
                        damperCoefStruct,Spring::SpringType::STRUCT));
                }
                // Y axis (j -> j+1)
                if (j + 1 < particleNumPerEdge) {
                    int neighbor = i * particleNumPerFace + (j + 1) * particleNumPerEdge + k;
                    springs.push_back(Spring(idx, neighbor, structualLength, springCoefStruct, 
                        damperCoefStruct,Spring::SpringType::STRUCT));
                }
                // Z axis (k -> k+1)
                if (k + 1 < particleNumPerEdge) {
                    int neighbor = i * particleNumPerFace + j * particleNumPerEdge + (k + 1);
                    springs.push_back(Spring(idx, neighbor, structualLength, springCoefStruct, 
                        damperCoefStruct,Spring::SpringType::STRUCT));
                }
            }
        }
    }

    // shear
    // connect diagonal
    for (int i = 0; i < particleNumPerEdge; i++) {
        for (int j = 0; j < particleNumPerEdge; j++) {
            for (int k = 0; k < particleNumPerEdge; k++) {
                int idx = i * particleNumPerFace + j * particleNumPerEdge + k;
                // 已3X3的中心為原點
                for (int di = -1; di <= 1; di++) {
                    for (int dj = -1; dj <= 1; dj++) {
                        for (int dk = -1; dk <= 1; dk++) {
                            // 排除中心自己
                            if (di == 0 && dj == 0 && dk == 0) continue;

                            // 排除struct的方向 (只有一個方向為1)
                            int nonZero = (di != 0) + (dj != 0) + (dk != 0);
                            if (nonZero <= 1) continue;

                            int neighbor_i = i + di;
                            int neighbor_j = j + dj;
                            int neighbor_k = k + dk;

                            // 邊界檢查
                            if (neighbor_i < 0 || neighbor_i >= particleNumPerEdge || neighbor_j < 0 
                                || neighbor_j >= particleNumPerEdge || neighbor_k < 0 ||neighbor_k >= particleNumPerEdge)
                                continue;

                            int neighborIdx = neighbor_i * particleNumPerFace + neighbor_j * particleNumPerEdge + neighbor_k;

                            // 避免重複：只連到比自己大的 index
                            if (neighborIdx <= idx) continue;

                            // 計算restLength
                            float shearLength =
                                (particles[idx].getPosition() - particles[neighborIdx].getPosition()).norm();

                            springs.push_back(Spring(idx, neighborIdx, shearLength, springCoefShear, damperCoefShear,
                                                     Spring::SpringType::SHEAR));
                        }
                    }
                }
            }
        }
    }

    // bend
    // connect 2 steps away
    float bendLength = 2 * structualLength;
    for (int i = 0; i < particleNumPerEdge; i++) {
        for (int j = 0; j < particleNumPerEdge; j++) {
            for (int k = 0; k < particleNumPerEdge; k++) {
                int idx = i * particleNumPerFace + j * particleNumPerEdge + k;

                // X axis (i -> i+2)
                if (i + 2 < particleNumPerEdge) {
                    int neighbor = (i + 2) * particleNumPerFace + j * particleNumPerEdge + k;
                    springs.push_back(Spring(idx, neighbor, bendLength, springCoefBending, 
                        damperCoefBending,Spring::SpringType::BENDING));
                }
                // Y axis (j -> j+2)
                if (j + 2 < particleNumPerEdge) {
                    int neighbor = i * particleNumPerFace + (j + 2) * particleNumPerEdge + k;
                    springs.push_back(Spring(idx, neighbor, bendLength, springCoefBending, 
                        damperCoefBending,Spring::SpringType::BENDING));
                }
                // Z axis (k -> k+2)
                if (k + 2 < particleNumPerEdge) {
                    int neighbor = i * particleNumPerFace + j * particleNumPerEdge + (k + 2);
                    springs.push_back(Spring(idx, neighbor, bendLength, springCoefBending, 
                        damperCoefBending,Spring::SpringType::BENDING));
                }
            }
        }
    }
    int structCount = 0, shearCount = 0, bendCount = 0;
    for (auto &spring : springs) {
        if (spring.getType() == Spring::SpringType::STRUCT) {
            structCount++;
        } else if (spring.getType() == Spring::SpringType::SHEAR) {
            shearCount++;
        } else if (spring.getType() == Spring::SpringType::BENDING) {
            bendCount++;
        }
    }

    std::cout << "[Debug] initializeSpring():\n"
              << "  STRUCT springs = " << structCount << "\n"
              << "  SHEAR  springs = " << shearCount << "\n"
              << "  BENDING springs = " << bendCount << "\n"
              << "  Total   springs = " << springs.size() << "\n";

}

void Jelly::updateSpringCoef(const float a_cdSpringCoef, const Spring::SpringType a_cSpringType) {
    for (unsigned int uiI = 0; uiI < springs.size(); uiI++) {
        if (springs[uiI].getType() == a_cSpringType) {
            springs[uiI].setSpringCoef(a_cdSpringCoef);
        }
    }
}

void Jelly::updateDamperCoef(const float a_cdDamperCoef, const Spring::SpringType a_cSpringType) {
    for (unsigned int uiI = 0; uiI < springs.size(); uiI++) {
        if (springs[uiI].getType() == a_cSpringType) {
            springs[uiI].setDamperCoef(a_cdDamperCoef);
        }
    }
}
}  //  namespace simulation
