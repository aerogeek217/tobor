use crate::geom::{Aabb, Vec2};
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Terrain polylines are solid ribbons, not infinitely thin lines: every point
/// within this distance (metres) of a polyline is inside terrain. The surface
/// robots stand on, and that rangefinders see, is therefore this far from the
/// authored line, on both sides. Renderers draw terrain this thick so robots
/// visibly rest on it.
pub const TERRAIN_HALF_THICKNESS: f32 = 0.02;

/// A course: static terrain plus a start and a goal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct CourseSpec {
    pub id: String,
    pub name: String,
    /// Static terrain. Each polyline is solid to robots from both sides.
    pub terrain: Vec<Polyline>,
    /// Spawn point, normally on the ground. The robot is placed in its rest
    /// pose with its bounding box centred horizontally on `start.x` and the
    /// bottom of its bounding box a small clearance above `start.y`.
    pub start: Vec2,
    /// The goal flag, normally on the ground.
    pub goal: Vec2,
    /// The goal is reached when any robot part comes within this distance of
    /// `goal`.
    pub goal_radius: f32,
    /// How the trainer may use this course when it is in the library.
    pub role: CourseRole,
}

/// An open chain of points. To close a loop, repeat the first point at the end.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct Polyline {
    pub points: Vec<Vec2>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum CourseRole {
    /// May be mixed into training.
    Train,
    /// Held out: only ever used to measure generalisation.
    Test,
}

impl CourseSpec {
    /// True if the goal is left of the start. The simulator runs such courses
    /// mirrored (see [`CourseSpec::mirrored`]) so the robot always travels
    /// toward +x.
    pub fn is_leftward(&self) -> bool {
        self.goal.x < self.start.x
    }

    /// This course reflected across the vertical axis x = 0.
    pub fn mirrored(&self) -> CourseSpec {
        CourseSpec {
            id: self.id.clone(),
            name: self.name.clone(),
            terrain: self
                .terrain
                .iter()
                .map(|pl| Polyline {
                    points: pl.points.iter().map(|p| p.mirrored_x()).collect(),
                })
                .collect(),
            start: self.start.mirrored_x(),
            goal: self.goal.mirrored_x(),
            goal_radius: self.goal_radius,
            role: self.role,
        }
    }

    /// Bounding box of terrain, start and goal.
    pub fn bounds(&self) -> Aabb {
        let mut bb = Aabb::EMPTY;
        for pl in &self.terrain {
            for &p in &pl.points {
                bb.include(p);
            }
        }
        bb.include(self.start);
        bb.include(self.goal);
        bb
    }

    pub fn point_count(&self) -> usize {
        self.terrain.iter().map(|pl| pl.points.len()).sum()
    }
}
