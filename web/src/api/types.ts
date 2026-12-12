// Barrel over the generated protocol types (web/src/protocol is generated from
// crates/model by ts-rs: never edit those files) plus the protocol constants,
// which ts-rs does not export.
export type { Aabb } from "../protocol/Aabb";
export type { AngleLimits } from "../protocol/AngleLimits";
export type { ApiError } from "../protocol/ApiError";
export type { BodyBudget } from "../protocol/BodyBudget";
export type { BodyPlan } from "../protocol/BodyPlan";
export type { BodyPlanRequest } from "../protocol/BodyPlanRequest";
export type { BodyStats } from "../protocol/BodyStats";
export type { BodyTuning } from "../protocol/BodyTuning";
export type { BrainSnapshot } from "../protocol/BrainSnapshot";
export type { BrainSpec } from "../protocol/BrainSpec";
export type { ClientMsg } from "../protocol/ClientMsg";
export type { CourseRef } from "../protocol/CourseRef";
export type { CourseRole } from "../protocol/CourseRole";
export type { CourseScore } from "../protocol/CourseScore";
export type { CourseSpec } from "../protocol/CourseSpec";
export type { EndReason } from "../protocol/EndReason";
export type { EpisodeResult } from "../protocol/EpisodeResult";
export type { EvalStats } from "../protocol/EvalStats";
export type { FitnessWeights } from "../protocol/FitnessWeights";
export type { GenParams } from "../protocol/GenParams";
export type { GenStats } from "../protocol/GenStats";
export type { IoGroup } from "../protocol/IoGroup";
export type { IoLabel } from "../protocol/IoLabel";
export type { IoLayout } from "../protocol/IoLayout";
export type { Issue } from "../protocol/Issue";
export type { IssueTarget } from "../protocol/IssueTarget";
export type { JointSpec } from "../protocol/JointSpec";
export type { Motion } from "../protocol/Motion";
export type { Learner } from "../protocol/Learner";
export type { LearnerKind } from "../protocol/LearnerKind";
export type { MotorSpec } from "../protocol/MotorSpec";
export type { MoverShape } from "../protocol/MoverShape";
export type { MovingPart } from "../protocol/MovingPart";
export type { PartShape } from "../protocol/PartShape";
export type { PartSpec } from "../protocol/PartSpec";
export type { Polyline } from "../protocol/Polyline";
export type { Randomization } from "../protocol/Randomization";
export type { ReplayHeader } from "../protocol/ReplayHeader";
export type { ReplayRobotInfo } from "../protocol/ReplayRobotInfo";
export type { ReplayWho } from "../protocol/ReplayWho";
export type { ReinforcementConfig } from "../protocol/ReinforcementConfig";
export type { RobotSpec } from "../protocol/RobotSpec";
export type { RunDetail } from "../protocol/RunDetail";
export type { RunStatus } from "../protocol/RunStatus";
export type { RunSummary } from "../protocol/RunSummary";
export type { SensorSpec } from "../protocol/SensorSpec";
export type { ServerMsg } from "../protocol/ServerMsg";
export type { SetScore } from "../protocol/SetScore";
export type { Severity } from "../protocol/Severity";
export type { TerrainConfig } from "../protocol/TerrainConfig";
export type { TerrainFeature } from "../protocol/TerrainFeature";
export type { TrainConfig } from "../protocol/TrainConfig";
export type { Vec2 } from "../protocol/Vec2";
export type { AdoptRequest } from "../protocol/AdoptRequest";
export type { AdoptResponse } from "../protocol/AdoptResponse";
export type { BodyChange as StructureChange } from "../protocol/BodyChange";
export type { BodySearchConfig } from "../protocol/BodySearchConfig";
export type { BodySearchSummary } from "../protocol/BodySearchSummary";
export type { BodyVariant } from "../protocol/BodyVariant";
export type { SearchBody } from "../protocol/SearchBody";
export type { SearchDetail } from "../protocol/SearchDetail";
export type { SearchInfo } from "../protocol/SearchInfo";
export type { SearchRef } from "../protocol/SearchRef";
export type { SearchSettings } from "../protocol/SearchSettings";
export type { StructureChanges } from "../protocol/StructureChanges";
export type { VariantScore } from "../protocol/VariantScore";

import type { TerrainFeature } from "../protocol/TerrainFeature";

// Constants mirrored from crates/model/src/protocol.rs, layout.rs and limits.rs.
export const PROTOCOL_VERSION = 2;
export const TRAJ_MAGIC = 0x324a5254; // "TRJ2" little-endian (trajectory format 2: moving parts)
export const TRAJ_HEADER_BYTES = 40;
export const TRAJ_KIND_REPLAY = 0;
export const TRAJ_KIND_PLAYGROUND = 1;
export const TRAJ_FPS = 60;
export const DEFAULT_PORT = 7717;
/** Metres. Terrain lines are solid ribbons this far to each side of the
 *  authored polyline (TERRAIN_HALF_THICKNESS in crates/model/src/course.rs). */
export const TERRAIN_HALF_THICKNESS = 0.02;

export const ANGULAR_SPEED_REF = 10;
export const GOAL_DIST_SCALES = 20;
export const OBS_CLAMP = 3;
export const GRAVITY = 9.81;

/** `BrainSpec::default()` in train.rs. */
export const DEFAULT_CLOCK_HZ = 1.5;
export const DEFAULT_HIDDEN = [32, 32];

/** `TerrainFeature::STATIC`: static terrain only, what a new run uses unless told otherwise. */
export const STATIC_TERRAIN_FEATURES: TerrainFeature[] = ["flat", "slope", "rough", "step", "stairs", "gap", "hurdle"];
/** `TerrainFeature::MOVING`: the kinds that put moving parts on the course (off by default). */
export const MOVING_TERRAIN_FEATURES: TerrainFeature[] = ["platform", "seesaw", "loose"];
/** `TerrainFeature::ALL`: STATIC then MOVING. */
export const ALL_TERRAIN_FEATURES: TerrainFeature[] = [...STATIC_TERRAIN_FEATURES, ...MOVING_TERRAIN_FEATURES];

export const LIMITS = {
  MAX_PARTS: 32,
  MAX_JOINTS: 48,
  MAX_SENSORS: 24,
  MIN_RADIUS: 0.01,
  MAX_RADIUS: 5.0,
  MAX_ROBOT_EXTENT: 20.0,
  MIN_DENSITY: 1.0,
  MAX_DENSITY: 2000.0,
  MAX_FRICTION: 4.0,
  MAX_TORQUE: 20000.0,
  MAX_HINGE_DAMPING: 1.0e8,
  MAX_MOTOR_SPEED: 60.0,
  MAX_RANGE: 30.0,
  MAX_POLYLINES: 256,
  MAX_COURSE_POINTS: 20000,
  MAX_COURSE_EXTENT: 2000.0,
  MAX_MOVING_PARTS: 16,
  MIN_SLIDE_PERIOD: 0.5,
  MAX_SLIDE_PERIOD: 120.0,
  MAX_SLIDE_SPEED: 20.0,
  MAX_TURN_SPEED: 10.0,
} as const;
