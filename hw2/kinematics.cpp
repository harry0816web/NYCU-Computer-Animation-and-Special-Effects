#include "simulation/kinematics.h"

#include <cmath>
#include <iostream>
#include "Eigen/Dense"
#include "acclaim/bone.h"
#include "util/helper.h"

namespace kinematics {
void forwardSolver(const acclaim::Posture& posture, acclaim::Bone* bone) {
    // TODO#1: Forward Kinematic
    // Hint:
    // - Traverse the skeleton tree from root to leaves.
    // - Compute each bone's global rotation and global position.
    // - Use local rotation (from posture) and bone hierarchy (parent rotation, offset, etc).
    // - Remember to update both bone->start_position and bone->end_position.
    // - Use bone->rotation to store global rotation (after combining parent, local, etc).
    // 1) If this is the root (no parent), its global rotation is just its
    //    precomputed parent->current (axis) rotation combined with any
    //    translation DOF from posture.
    // Compute the local transformation for this bone
    // Start from the bone's initial orientation relative to its parent
    // 1) build the per‐bone “local” rotation from your AMC Euler angles


    // local rotation
    Eigen::Affine3d localRot(util::rotateDegreeZYX(posture.bone_rotations[bone->idx]));

    if (bone->parent) {
        // not root, start from end position of parent
        bone->start_position = bone->parent->end_position;
        // parent rotation * angle between 2 bones * local ratation
        bone->rotation = bone->parent->rotation * bone->rot_parent_current * localRot;
    } else {
        // root, start from root origin position
        bone->start_position = posture.bone_translations[bone->idx];
        bone->rotation = bone->rot_parent_current * localRot;
    }

    // cal endpoint
    Eigen::Vector3d dir = bone->dir.head<3>();
    Eigen::Vector3d offset = bone->rotation * (dir * bone->length);
    bone->end_position.head<3>() = bone->start_position.head<3>() + offset;
    // represent point
    bone->end_position[3] = 1.0;

    // dfs traverse
    if (bone->child) forwardSolver(posture, bone->child);
    if (bone->sibling) forwardSolver(posture, bone->sibling);
}

Eigen::VectorXd pseudoInverseLinearSolver(const Eigen::Matrix4Xd& Jacobian, const Eigen::Vector4d& target) {
    //Eigen::VectorXd deltatheta;
    // TODO#2: Inverse linear solver (find x which min(| jacobian * x - target |))
    // Hint:
    //   1. Linear algebra - least squares solution
    //   2. https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse#Construction
    // Note:
    //   1. SVD or other pseudo-inverse method is useful
    //   2. Some of them have some limitation, if you use that method you should check it.

       // compute SVD
       Eigen::JacobiSVD<Eigen::Matrix4Xd> svd(Jacobian, Eigen::ComputeThinU | Eigen::ComputeThinV);
       // solve the least squares problem J x => target
       Eigen::VectorXd deltatheta = svd.solve(target);
       return deltatheta;
}

/**
 * @brief Perform inverse kinematics (IK)
 *
 * @param target_pos The position where `end_bone` will move to.
 * @param obs_pos The position where the obstacle is at
 * @param obsActive Whether the obstacle is active or not
 * @param start_bone This bone is the last bone you can move while doing IK
 * @param end_bone This bone will try to reach `target_pos`
 * @param posture The original AMC motion's reference, you need to modify this
 *
 * @return True if IK is stable (HW2 bonus)
 */
bool inverseJacobianIKSolver(const Eigen::Vector4d &target_pos, const Eigen::Vector4d &obs_pos, bool obsActive,
                             acclaim::Bone *start_bone, acclaim::Bone *end_bone, acclaim::Posture &posture) {
    constexpr int max_iteration = 1000;
    constexpr double epsilon = 1E-3;
    constexpr double step = 0.1;
    constexpr double obsAvoidThreshold = 1.01;  // if bone is within 1 unit from obstacle

    // Since bone stores in bones[i] that i == bone->idx, we can use bone - bone->idx to find bones[0] which is the
    // root.
    acclaim::Bone *root_bone = start_bone - start_bone->idx;

    // TODO#3:
    // Perform inverse kinematics (IK)
    // HINTs will tell you what should do in that area.
    // Of course you can ignore it (Any code below this line) and write your own code.
    acclaim::Posture original_posture(posture);


    // TODO#3-1:
    // Calculate number of bones need to move to perform IK, store in `bone_num`
    // (a.k.a. how may bones from end_bone to its parent than to start_bone (include both side))
    // Store the bones need to move to perform IK into boneList
    // Hint:
    //   1. Traverse from end_bone to start_bone is easier than start to end (since there is only 1 parent)
    //   2. If start bone is not reachable from end. Go to root first.
    // Note:
    //   1. Both start and end should be in the list

    // bones need to move
    size_t bone_num = 0;
    std::vector<acclaim::Bone *> boneList;
    for (acclaim::Bone *b = end_bone; b; b = b->parent) {
        boneList.push_back(b);
        if (b == start_bone) break;
    }
    bone_num = boneList.size();
    if (bone_num == 0) {
        return false;
    }
    acclaim::Bone *current = end_bone;
    Eigen::Matrix4Xd Jacobian(4, 3 * bone_num);
    Jacobian.setZero();
    for (int iter = 0; iter < max_iteration; ++iter) {
        forwardSolver(posture, root_bone);
        Eigen::Vector4d desiredVector = target_pos - end_bone->end_position;

        if (desiredVector.head<3>().norm() < epsilon) {
            return true;
        }
        // TODO#3-2 (compute jacobian)
        //   1. Compute arm vectors
        //   2. Compute jacobian columns, store in `Jacobian`
        // Hint:
        //   1. You should not put rotation in jacobian if it doesn't have that DoF.
        //   2. jacobian.col(/* some column index */) = /* jacobian column */
        Eigen::Vector3d pe = end_bone->end_position.head<3>();
        for (int i = 0; i < bone_num; ++i) {
            auto b = boneList[i];
            Eigen::Vector3d ps = b->start_position.head<3>();
            Eigen::Matrix3d Rw = b->rotation.linear();
            for (int axis = 0; axis < 3; ++axis) {
                bool hasDOF = (axis == 0 && b->dofrx) || (axis == 1 && b->dofry) || (axis == 2 && b->dofrz);
                if (!hasDOF) continue;
                Eigen::Vector3d u_local = (axis == 0   ? Eigen::Vector3d::UnitX()
                                           : axis == 1 ? Eigen::Vector3d::UnitY()
                                                       : Eigen::Vector3d::UnitZ());
                Eigen::Vector3d u = Rw * u_local;
                Jacobian.block<3, 1>(0, 3 * i + axis) = u.cross(pe - ps);
            }
        }
        // TODO#3-3 (obstacle avoidance)
        //  1. Iterate through all bones in `boneList`.
        //  2. Compute the center of each bone (average of start and end positions).
        //  3. Calculate the vector from obstacle center to bone center.
        //  4. If distance is below threshold, compute repulsive vector.
        //  5. Add this repulsive vector to `desiredVector`.
        // Hint:
        // - Use a constant threshold distance to determine proximity.
        // - The repulsive vector should point away from the obstacle.
        // - Use `.head<3>().norm()` to compute 3D distance from a 4D vector.
        // - Normalize the repulsive vector and scale it based on how close it is.
        if (obsActive) {
            for (auto b : boneList) {
                Eigen::Vector4d center = (b->start_position + b->end_position) * 0.5;
                Eigen::Vector3d obsDiff = center.head<3>() - obs_pos.head<3>();
                double dist = obsDiff.norm();
                if (dist < obsAvoidThreshold) {
                    // bone方向靠近obstacle
                    if (desiredVector.head<3>().dot(obsDiff) < 0) {
                        Eigen::Vector3d repulse = obsDiff.normalized() * (obsAvoidThreshold - dist);
                        // add repulse to deviate
                        desiredVector.head<3>() += repulse;
                    }
                }
            }
        }

        Eigen::VectorXd deltatheta(3 * bone_num);
        deltatheta = step * pseudoInverseLinearSolver(Jacobian, desiredVector);
        // TODO#3-4 (update rotation)
        //   Update `posture.bone_rotation` (in euler angle / degrees) using deltaTheta
        // Hint:
        //   1. You can ignore rotation limit of the bone.
        // Bonus:
        //   1. You cannot ignore rotation limit of the bone.
        for (int i = 0; i < bone_num; ++i) {
            auto b = boneList[i];
            auto &e = posture.bone_rotations[b->idx];
            for (int axis = 0; axis < 3; ++axis) {
                bool hasDOF = (axis == 0 && b->dofrx) || (axis == 1 && b->dofry) || (axis == 2 && b->dofrz);
                if (!hasDOF) continue;
                double ddeg = deltatheta(3 * i + axis) * 180.0 / std::acos(-1);
                e[axis] += ddeg;
            }
            // rotation limit
            e[0] = std::clamp(e[0], double(b->rxmin), double(b->rxmax));
            e[1] = std::clamp(e[1], double(b->rymin), double(b->rymax));
            e[2] = std::clamp(e[2], double(b->rzmin), double(b->rzmax));
        }
    }
    //posture = original_posture;
    //forwardSolver(posture, root_bone);
    //return false;
    // TODO#3-5
    // Return whether IK is stable
    // i.e. whether the ball is reachable
    // Hint:
    //      1. comment out the line here and return whether the IK is stable or not
    //      2. if the ball is reachable,  swinging its hand in air
    // Iterate over each chain to check if the target is reachable
    bool reachable = true;
    double initDist = (end_bone->end_position - target_pos).head<3>().norm();

    // If the distance is above the threshold, the target is not reachable
    if (initDist > epsilon) {
        reachable = false;
    }

    if (!reachable) {
        posture = original_posture;
        forwardSolver(posture, start_bone);
        return false;
    } else {
        original_posture = posture;
        return true;
    }
}

}  // namespace kinematics





