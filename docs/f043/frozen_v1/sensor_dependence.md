# Where simulator state is used, and what a real system would have to measure

## Before motion (planning)
| Use | Simulator quantity | Real replacement |
|---|---|---|
| Grasp candidates (Phase 1 records) | cup collision mesh and resting pose; ray casts on the mesh | object model + 6-DoF pose estimate of the cup in the drawer |
| Lift-off height (clearance scan) | distance of the lifted cup to every scene geom (floor, cabinet panel above) | scene model of the drawer cavity incl. the panel under the counter, registered to the robot |
| Path search (swept-path checker) | cup mesh carried rigidly, all fixture and arm collision geoms, IK on the robot model | same scene and object models; robot kinematic model (available) |
| Ranking (pinch torque, lever arm) | cup mass and centre of mass | object model with inertial properties, or a conservative default |

## During motion (control)
| Use | Simulator quantity | Rate | Real replacement and needed accuracy |
|---|---|---|---|
| Cup-frame compensation (`comp`, in reorient, withdraw_lift, level and carried holds) | cup body pose and hand pose -> cup pose in the hand frame | every policy step (20 Hz) | in-hand 6-DoF cup tracking. It corrects 4-6 mm / 0.03-0.04 rad of creep against 2-4 mm of clearance margin, so errors must stay around 1 mm at the cup's far end, i.e. about 0.005 rad in orientation over a 15 cm lever |
| Lift-off completion guard | minimum distance of the cup to all non-gripper geoms; hand position error | every step of the settle | cup pose + scene model (as above), or a direct height measurement of the cup above the drawer floor to about 0.5 mm |
| Checkpoints | cup rise, yaw, position relative to the counter lip, height above the counter; pad contacts; finger gap | at each checkpoint | cup pose + scene model; tactile or force sensing on both pads; finger encoders (available) |

## During motion (monitors that stop the run)
| Monitor | Simulator quantity | Real replacement |
|---|---|---|
| Robot contact with fixtures; non-gripper contact with the cup | contact list | joint-torque / wrist force-torque contact detection |
| Arm clearance (3 cm free, 1.8 cm near) | distances arm geoms to scene geoms | robot model + registered scene model (or proximity sensing) |
| Carried-cup clearance (1.8 cm) | distances cup geoms to scene geoms | in-hand cup pose + scene model |
| Grasp slip (10 mm / 0.15 rad), pad loss | cup pose in the hand; pad contacts | in-hand cup tracking; tactile sensing |
| Cup contact after lift-off; cup disturbed before grasp | contact list; cup pose | cup tracking; contact detection |
| Joint margin, tracking and orientation error, base drift | joint and site states | encoders and forward kinematics (available) |

Not simulator-dependent: the command interface (delta OSC), speed caps, path-parameterised tracking, latched hold.
