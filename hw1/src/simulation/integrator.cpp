#include "integrator.h"
#include <iostream>

#include <vector>
namespace simulation {
// Factory
std::unique_ptr<Integrator> IntegratorFactory::CreateIntegrator(IntegratorType type) {
    switch (type) {
        case simulation::IntegratorType::ExplicitEuler:
            return std::make_unique<ExplicitEulerIntegrator>();
        case simulation::IntegratorType::ImplicitEuler:
            return std::make_unique<ImplicitEulerIntegrator>();
        case simulation::IntegratorType::MidpointEuler:
            return std::make_unique<MidpointEulerIntegrator>();
        case simulation::IntegratorType::RungeKuttaFourth:
            return std::make_unique<RungeKuttaFourthIntegrator>();
        default:
            throw std::invalid_argument("TerrainFactory::CreateTerrain : invalid TerrainType");
            break;
    }
    return nullptr;
}

//
// ExplicitEulerIntegrator
//

IntegratorType ExplicitEulerIntegrator::getType() { return IntegratorType::ExplicitEuler; }

void ExplicitEulerIntegrator::integrate(MassSpringSystem& particleSystem) {
    // TODO#4-1: Integrate position and velocity
    //   1. Integrate position using current velocity.
    //   2. Integrate velocity using current acceleration.
    //   3. Clear force
    // Note:
    //   1. You should do this first because it is very simple. Then you can check whether your collision is correct or
    //   not.
    //   2. See functions in `particle.h` if you don't know how to access data.
    //   3. You can access data and function in particleSystem.elevatorTerrain
    //   4. Review "ODE_basics.pptx" from p.15 - p.16
    float delta_T = particleSystem.deltaTime;

    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        int particleNum = jelly->getParticleNum();

        for (int i = 0; i < particleNum; i++) {
            Particle& particle = jelly->getParticle(i);

            // get a and v
            Eigen::Vector3f velocity = particle.getVelocity();   
            Eigen::Vector3f acceleration = particle.getAcceleration();  

            // x_{n+1} = x_n + v_n * delta_T
            Eigen::Vector3f newPosition = particle.getPosition() + velocity * delta_T;
            particle.setPosition(newPosition);  // setPosition()

            // v_{n+1} = v_n + a_n * delta_T
            Eigen::Vector3f newVelocity = velocity + acceleration * delta_T;
            particle.setVelocity(newVelocity); 

            // clear force
            particle.setForce(Eigen::Vector3f::Zero()); 
        }
    }
    // explicitEuler for Elevator
    Terrain* elevator = particleSystem.elevatorTerrain.get();
    if (elevator) {
        Eigen::Vector3f acceleration = elevator->getAcceleration();
        Eigen::Vector3f newVelocity = elevator->getVelocity() + acceleration * delta_T;
        Eigen::Vector3f newPosition = elevator->getPosition() + newVelocity * delta_T;

        elevator->setVelocity(newVelocity);
        elevator->setPosition(newPosition);
        elevator->setForce(Eigen::Vector3f::Zero());
    }
}

//
// ImplicitEulerIntegrator
//

IntegratorType ImplicitEulerIntegrator::getType() { return IntegratorType::ImplicitEuler; }

void ImplicitEulerIntegrator::integrate(MassSpringSystem& particleSystem) {
    // TODO#4-2: Integrate position and velocity
    //   1. Backup original particles' data.
    //   2. Integrate position and velocity using explicit euler to get Xn+1.
    //   3. Compute refined Xn+1 and Vn+1 using (1.) and (2.).
    // Note:
    //   1. Use `MassSpringSystem::computeJellyForce`and `MassSpringSystem::computeElevatorForce`
    //      with modified position and velocity to get Xn+1.
    //   2. See functions in `particle.h` if you don't know how to access data.
    //   3. You can access data and function in particleSystem.elevatorTerrain
    //   4. Remember to reset particleSystem.elevatorCounter back to the original state
    //   5. Review "ODE_implicit.pptx" from p.18 - p.19
    float dt = particleSystem.deltaTime;

    // 紀錄原始電梯狀態
    int backupElevatorCounter = particleSystem.elevatorCounter;
    Eigen::Vector3f elevatorPosBackup = particleSystem.elevatorTerrain->getPosition();
    Eigen::Vector3f elevatorVelBackup = particleSystem.elevatorTerrain->getVelocity();

    // 紀錄原始粒子狀態
    std::vector<Eigen::Vector3f> backupPos;
    std::vector<Eigen::Vector3f> backupVel;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++) {
            Particle& p = jelly->getParticle(i);
            backupPos.push_back(p.getPosition());
            backupVel.push_back(p.getVelocity());
        }
    }

    // get xn+1 and vn+1 with explicit euler
    int index = 0;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++, index++) {
            Particle& p = jelly->getParticle(i);
            // use current v and a to get xn+1 and vn+1
            Eigen::Vector3f a = p.getAcceleration();
            p.setPosition(p.getPosition() + p.getVelocity() * dt);
            p.setVelocity(p.getVelocity() + a * dt);
            p.setForce(Eigen::Vector3f::Zero());
        }
    }

    // get elvator xn+1 and vn+1 with explicit euler
    Terrain* elevator = particleSystem.elevatorTerrain.get();
    if (elevator) {
        Eigen::Vector3f acc = elevator->getAcceleration();
        Eigen::Vector3f vel = elevator->getVelocity() + acc * dt;
        elevator->setVelocity(vel);
        Eigen::Vector3f pos = elevator->getPosition() + vel * dt;
        elevator->setPosition(pos);
        elevator->setForce(Eigen::Vector3f::Zero());
    }

    // calculate force with xn+1 and vn+1
    particleSystem.computeAllForce();
    particleSystem.computeElevatorForce();

    // vn+1 = vn + dt * an+1
    int idx = 0;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++, idx++) {
            Particle& p = jelly->getParticle(i);
            // update with new acceleration
            Eigen::Vector3f a_new = p.getAcceleration();
            // vn+1 = vn + dt * an+1
            Eigen::Vector3f v_new = backupVel[idx] + a_new * dt;
            p.setVelocity(v_new);
            // xn+1 = xn + dt * vn+1
            Eigen::Vector3f x_new = backupPos[idx] + v_new * dt;
            p.setPosition(x_new);

            p.setForce(Eigen::Vector3f::Zero());
        }
    }

    // update elevator with new acceleration
    if (elevator) {
        Eigen::Vector3f a_new = elevator->getAcceleration();
        Eigen::Vector3f v_new = elevatorVelBackup + a_new * dt;
        elevator->setVelocity(v_new);
        Eigen::Vector3f x_new = elevatorPosBackup + v_new * dt;
        elevator->setPosition(x_new);
        elevator->setForce(Eigen::Vector3f::Zero());
    }

    // reset elevator counter
    particleSystem.elevatorCounter = backupElevatorCounter;
}

//
// MidpointEulerIntegrator
//

IntegratorType MidpointEulerIntegrator::getType() { return IntegratorType::MidpointEuler; }

void MidpointEulerIntegrator::integrate(MassSpringSystem& particleSystem) {
    // TODO#4-3: Integrate position and velocity
    //   1. Backup original particles' data.
    //   2. Integrate position and velocity using explicit euler to get Xn+1.
    //   3. Compute refined Xn+1 using (1.) and (2.).
    // Note:
    //   1. Use `MassSpringSystem::computeJellyForce`and `MassSpringSystem::computeElevatorForce`
    //      with modified position and velocity to get Xn+1.
    //   2. See functions in `particle.h` if you don't know how to access data.
    //   3. You can access data and function in particleSystem.elevatorTerrain
    //   4. Remember to reset particleSystem.elevatorCounter back to the original state
    //   5. Review "ODE_basics.pptx" from p.18 - p.19
    float delta_T = particleSystem.deltaTime;
    float halfDelta_T = delta_T * 0.5f;
    int backupElevatorCounter = particleSystem.elevatorCounter;

    // 紀錄原始粒子狀態
    std::vector<Eigen::Vector3f> backupPositions;
    std::vector<Eigen::Vector3f> backupVelocities;
    std::vector<Eigen::Vector3f> midpointVelocities;
        
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        int particleNum = jelly->getParticleNum();
        for (int i = 0; i < particleNum; i++) {
            Particle& p = jelly->getParticle(i);
            backupPositions.push_back(p.getPosition());
            backupVelocities.push_back(p.getVelocity());
        }
    }

    // 紀錄原始電梯狀態
    Terrain* elevator = particleSystem.elevatorTerrain.get();
    Eigen::Vector3f elevatorVelBackup = elevator->getVelocity();
    Eigen::Vector3f elevatorPosBackup = elevator->getPosition();

    // get midpoint state with explicit euler
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        int particleNum = jelly->getParticleNum();
        for (int i = 0; i < particleNum; i++) {
            Particle& p = jelly->getParticle(i);

            // 用half deltaT計算中點狀態
            Eigen::Vector3f v = p.getVelocity();
            Eigen::Vector3f a = p.getAcceleration();
            Eigen::Vector3f v_mid = v + a * halfDelta_T;
            p.setVelocity(v_mid);
            midpointVelocities.push_back(v_mid);
            Eigen::Vector3f x_mid = p.getPosition() + v * halfDelta_T;
            p.setPosition(x_mid);

            p.setForce(Eigen::Vector3f::Zero());
        }
    }

    // get midpoint state for Elevator
    Eigen::Vector3f elevatorMidVel, elevatorMidPos;
    if (elevator) {
        Eigen::Vector3f a = elevator->getAcceleration();
        elevatorMidVel = elevatorVelBackup + a * halfDelta_T;
        elevator->setVelocity(elevatorMidVel);
        elevatorMidPos = elevatorPosBackup + elevatorVelBackup * halfDelta_T;
        elevator->setPosition(elevatorMidPos);

        elevator->setForce(Eigen::Vector3f::Zero());
    }    

    // calculate force with midpoint state
    particleSystem.computeAllForce();
    particleSystem.computeElevatorForce();

    // get final state with midpoint method
    int idx = 0;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        int particleNum = jelly->getParticleNum();
        for (int i = 0; i < particleNum; i++, idx++) {
            Particle& p = jelly->getParticle(i);
            // get acceleration at midpoint
            Eigen::Vector3f a_mid = p.getAcceleration();
            Eigen::Vector3f v_new = backupVelocities[idx] + a_mid * delta_T;
            p.setVelocity(v_new);
            Eigen::Vector3f x_new = backupPositions[idx] + midpointVelocities[idx] * delta_T;
            p.setPosition(x_new);

            p.setForce(Eigen::Vector3f::Zero());
        }
    }


    // update elevator
    if (elevator) {
        Eigen::Vector3f a_mid = elevator->getAcceleration();
        Eigen::Vector3f v_new = elevatorVelBackup + a_mid * delta_T;
        elevator->setVelocity(v_new);
        Eigen::Vector3f x_new = elevatorPosBackup + elevatorMidVel * delta_T;
        elevator->setPosition(x_new);

        elevator->setForce(Eigen::Vector3f::Zero());
    }



    // reset elevator counter
    particleSystem.elevatorCounter = backupElevatorCounter;
}

//
// RungeKuttaFourthIntegrator
//

IntegratorType RungeKuttaFourthIntegrator::getType() { return IntegratorType::RungeKuttaFourth; }

void RungeKuttaFourthIntegrator::integrate(MassSpringSystem& particleSystem) {
    struct StateStep {
        Eigen::Vector3f deltaVel;
        Eigen::Vector3f deltaPos;
    };
    // TODO#4-4: Integrate velocity and acceleration
    //   1. Backup original particles' data.
    //   2. Compute k1, k2, k3, k4
    //   3. Compute refined Xn+1 using (1.) and (2.).
    // Note:
    //   1. Use `MassSpringSystem::computeJellyForce`and `MassSpringSystem::computeElevatorForce`
    //      with modified position and velocity to get Xn+1.
    //   2. See functions in `particle.h` if you don't know how to access data.
    //   3. You can access data and function in particleSystem.elevatorTerrain
    //   4. Remember to reset particleSystem.elevatorCounter back to the original state
    //   5. StateStep struct is just a hint, you can use whatever you want.
    //   6. Review "ODE_basics.pptx" from p.21
    float dt = particleSystem.deltaTime;
    int backupElevatorCounter = particleSystem.elevatorCounter;

    // backup original state
    std::vector<Eigen::Vector3f> backupPos;
    std::vector<Eigen::Vector3f> backupVel;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++) {
            Particle& p = jelly->getParticle(i);
            backupPos.push_back(p.getPosition());
            backupVel.push_back(p.getVelocity());
        }
    }
    // backup elevator state
    Terrain* elevator = particleSystem.elevatorTerrain.get();
    Eigen::Vector3f elevatorPosBackup, elevatorVelBackup;
    if (elevator) {
        elevatorPosBackup = elevator->getPosition();
        elevatorVelBackup = elevator->getVelocity();
    }
    
    // k1
    std::vector<StateStep> k1;
    int k1_idx = 0;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++) {
            Particle& p = jelly->getParticle(i);
            Eigen::Vector3f a = p.getAcceleration();
            Eigen::Vector3f v = p.getVelocity();
            // update 
            p.setPosition(backupPos[k1_idx] + v * dt * 0.5f);
            p.setVelocity(backupVel[k1_idx] + a * dt * 0.5f);
            k1.push_back(StateStep{p.getAcceleration() * dt, p.getVelocity() * dt});
            k1_idx++;
        }
    }
    // k1 for elevator
    StateStep k1_elevator;
    if (elevator) {
        Eigen::Vector3f a = elevator->getAcceleration();
        Eigen::Vector3f v = elevator->getVelocity();
        elevator->setPosition(elevatorPosBackup + v * dt * 0.5f);
        elevator->setVelocity(elevatorVelBackup + a * dt * 0.5f);
        k1_elevator = StateStep{elevator->getAcceleration() * dt, elevator->getVelocity() * dt};
        elevator->setForce(Eigen::Vector3f::Zero());
    }

    // compute force for both particles and elevator
    particleSystem.computeAllForce();
    particleSystem.computeElevatorForce();

    // k2
    std::vector<StateStep> k2;
    int k2_idx = 0;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++) {
            Particle& p = jelly->getParticle(i);
            Eigen::Vector3f a = p.getAcceleration();
            Eigen::Vector3f v = p.getVelocity();
            // update
            p.setPosition(backupPos[k2_idx] + v * dt * 0.5f);
            p.setVelocity(backupVel[k2_idx] + a * dt * 0.5f);
            k2.push_back(StateStep{p.getAcceleration() * dt, p.getVelocity() * dt});
            k2_idx++;
        }
    }
    // k2 for elevator
    StateStep k2_elevator;
    if (elevator) {
        Eigen::Vector3f a = elevator->getAcceleration();
        Eigen::Vector3f v = elevator->getVelocity();
        elevator->setPosition(elevatorPosBackup + v * dt * 0.5f);
        elevator->setVelocity(elevatorVelBackup + a * dt * 0.5f);
        k2_elevator = StateStep{elevator->getAcceleration() * dt, elevator->getVelocity() * dt};
        elevator->setForce(Eigen::Vector3f::Zero());
    }

    // compute force for both particles and elevator
    particleSystem.computeAllForce();
    particleSystem.computeElevatorForce();

    // k3
    std::vector<StateStep> k3;
    int k3_idx = 0;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++) {
            Particle& p = jelly->getParticle(i);
            Eigen::Vector3f a = p.getAcceleration();
            Eigen::Vector3f v = p.getVelocity();
            // update
            p.setPosition(backupPos[k3_idx] + v * dt * 0.5f);
            p.setVelocity(backupVel[k3_idx] + a * dt * 0.5f);
            k3.push_back(StateStep{p.getAcceleration() * dt, p.getVelocity() * dt});
            k3_idx++;
        }
    }
    // k3 for elevator
    StateStep k3_elevator;
    if (elevator) {
        Eigen::Vector3f a = elevator->getAcceleration();
        Eigen::Vector3f v = elevator->getVelocity();
        elevator->setPosition(elevatorPosBackup + v * dt * 0.5f);
        elevator->setVelocity(elevatorVelBackup + a * dt * 0.5f);
        k3_elevator = StateStep{elevator->getAcceleration() * dt, elevator->getVelocity() * dt};
        elevator->setForce(Eigen::Vector3f::Zero());
    }

    // compute force for both particles and elevator
    particleSystem.computeAllForce();
    particleSystem.computeElevatorForce();

    // k4
    std::vector<StateStep> k4;
    int k4_idx = 0;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++) {
            Particle& p = jelly->getParticle(i);
            k4.push_back(StateStep{p.getAcceleration() * dt, p.getVelocity() * dt});
            k4_idx++;
        }
    }
    // k4 for elevator
    StateStep k4_elevator;
    if (elevator) {
        k4_elevator = StateStep{elevator->getAcceleration() * dt, elevator->getVelocity() * dt};
    }

    // update state
    int idx = 0;
    for (int jellyIdx = 0; jellyIdx < particleSystem.getJellyCount(); jellyIdx++) {
        Jelly* jelly = particleSystem.getJellyPointer(jellyIdx);
        for (int i = 0; i < jelly->getParticleNum(); i++, idx++) {
            Particle& p = jelly->getParticle(i);
            Eigen::Vector3f newPos =
                backupPos[idx] +
                (k1[idx].deltaPos + 2.0f * k2[idx].deltaPos + 2.0f * k3[idx].deltaPos + k4[idx].deltaPos) / 6.0f;
            Eigen::Vector3f newVel =
                backupVel[idx] +
                (k1[idx].deltaVel + 2.0f * k2[idx].deltaVel + 2.0f * k3[idx].deltaVel + k4[idx].deltaVel) / 6.0f;
            p.setPosition(newPos);
            p.setVelocity(newVel);
            p.setForce(Eigen::Vector3f::Zero());
        }
    }
    // update elevator
    if (elevator) {
        Eigen::Vector3f newPos = elevatorPosBackup + (k1_elevator.deltaPos + 2.0f * k2_elevator.deltaPos +
                                                      2.0f * k3_elevator.deltaPos + k4_elevator.deltaPos) /
                                                         6.0f;
        Eigen::Vector3f newVel = elevatorVelBackup + (k1_elevator.deltaVel + 2.0f * k2_elevator.deltaVel +
                                                      2.0f * k3_elevator.deltaVel + k4_elevator.deltaVel) /
                                                         6.0f;
        elevator->setPosition(newPos);
        elevator->setVelocity(newVel);
        elevator->setForce(Eigen::Vector3f::Zero());
    }

    // 9. 恢復 elevatorCounter
    particleSystem.elevatorCounter = backupElevatorCounter;
}
    
}  // namespace simulation
