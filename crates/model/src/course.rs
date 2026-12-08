use crate::geom::{Aabb, Vec2};
use crate::robot::{AngleLimits, PartShape};
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Terrain polylines are solid ribbons, not infinitely thin lines: every point
/// within this distance (metres) of a polyline is inside terrain. The surface
/// robots stand on, and that rangefinders see, is therefore this far from the
/// authored line, on both sides. Renderers draw terrain this thick so robots
/// visibly rest on it.
pub const TERRAIN_HALF_THICKNESS: f32 = 0.02;

/// A course: static terrain, any moving parts, a start and a goal.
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
    /// Moving parts: platforms, turning bars, seesaws and loose objects.
    /// Empty for a course of static terrain only (and in every course saved
    /// before moving parts existed).
    #[serde(default)]
    pub movers: Vec<MovingPart>,
}

/// The shape of a [`MovingPart`], in course space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum MoverShape {
    /// A bar: the segment `a`→`b` thickened by `radius` (rounded ends).
    Capsule { a: Vec2, b: Vec2, radius: f32 },
    /// A ball.
    Circle { center: Vec2, radius: f32 },
    /// A box, solid throughout: a rectangle `2 · half.x` wide and
    /// `2 · half.y` tall about `center`, turned by `angle` (radians,
    /// counter-clockwise). Its corners are rounded with `radius`, which is
    /// inside the stated size: the flat part of a side is
    /// `2 · (half − radius)` long.
    Box {
        center: Vec2,
        half: Vec2,
        angle: f32,
        radius: f32,
    },
}

impl MoverShape {
    /// The four corners of a box's outline before rounding, counter-clockwise
    /// from the one at `(+half.x, +half.y)` in the box's own frame.
    fn box_corners(center: Vec2, half: Vec2, angle: f32) -> [Vec2; 4] {
        let (sin, cos) = angle.sin_cos();
        let at = |x: f32, y: f32| Vec2::new(center.x + x * cos - y * sin, center.y + x * sin + y * cos);
        [
            at(half.x, half.y),
            at(-half.x, half.y),
            at(-half.x, -half.y),
            at(half.x, -half.y),
        ]
    }

    /// The corners of a box's outline before rounding (see
    /// [`MoverShape::Box`]); `None` for bars and balls.
    pub fn corners(&self) -> Option<[Vec2; 4]> {
        match *self {
            MoverShape::Box {
                center, half, angle, ..
            } => Some(Self::box_corners(center, half, angle)),
            _ => None,
        }
    }

    /// A box that holds the shape (for a `Box`, its unrounded outline).
    pub fn bounds(&self) -> Aabb {
        let mut bb = Aabb::EMPTY;
        match *self {
            MoverShape::Capsule { a, b, radius } => {
                for p in [a, b] {
                    bb.include(Vec2::new(p.x - radius, p.y - radius));
                    bb.include(Vec2::new(p.x + radius, p.y + radius));
                }
            }
            MoverShape::Circle { center, radius } => {
                bb.include(Vec2::new(center.x - radius, center.y - radius));
                bb.include(Vec2::new(center.x + radius, center.y + radius));
            }
            MoverShape::Box {
                center, half, angle, ..
            } => {
                for p in Self::box_corners(center, half, angle) {
                    bb.include(p);
                }
            }
        }
        bb
    }

    /// The radius: half a bar's thickness, a ball's radius, a box's corner
    /// rounding.
    pub fn radius(&self) -> f32 {
        match *self {
            MoverShape::Capsule { radius, .. } | MoverShape::Circle { radius, .. } | MoverShape::Box { radius, .. } => {
                radius
            }
        }
    }

    /// Geometric centre (also the centre of mass: density is uniform).
    pub fn center(&self) -> Vec2 {
        match *self {
            MoverShape::Capsule { a, b, .. } => (a + b) * 0.5,
            MoverShape::Circle { center, .. } | MoverShape::Box { center, .. } => center,
        }
    }

    /// Area in m², with a box's corners rounded.
    pub fn area(&self) -> f32 {
        let pi = std::f32::consts::PI;
        match *self {
            MoverShape::Capsule { a, b, radius } => a.distance(b) * 2.0 * radius + pi * radius * radius,
            MoverShape::Circle { radius, .. } => pi * radius * radius,
            MoverShape::Box { half, radius, .. } => 4.0 * half.x * half.y - (4.0 - pi) * radius * radius,
        }
    }

    /// The farthest any point of the shape is from `p`.
    pub fn farthest_from(&self, p: Vec2) -> f32 {
        match *self {
            MoverShape::Capsule { a, b, radius } => p.distance(a).max(p.distance(b)) + radius,
            MoverShape::Circle { center, radius } => p.distance(center) + radius,
            MoverShape::Box {
                center, half, angle, ..
            } => Self::box_corners(center, half, angle)
                .iter()
                .fold(0.0f32, |far, c| far.max(p.distance(*c))),
        }
    }

    /// This shape reflected across the vertical axis x = 0.
    pub fn mirrored_x(&self) -> MoverShape {
        match *self {
            MoverShape::Capsule { a, b, radius } => MoverShape::Capsule {
                a: a.mirrored_x(),
                b: b.mirrored_x(),
                radius,
            },
            MoverShape::Circle { center, radius } => MoverShape::Circle {
                center: center.mirrored_x(),
                radius,
            },
            MoverShape::Box {
                center,
                half,
                angle,
                radius,
            } => MoverShape::Box {
                center: center.mirrored_x(),
                half,
                angle: -angle,
                radius,
            },
        }
    }
}

impl From<PartShape> for MoverShape {
    fn from(s: PartShape) -> MoverShape {
        match s {
            PartShape::Capsule { a, b, radius } => MoverShape::Capsule { a, b, radius },
            PartShape::Circle { center, radius } => MoverShape::Circle { center, radius },
        }
    }
}

/// A moving part of a course: a bar, a ball or a box that slides, turns,
/// swings or lies loose (see [`Motion`]).
///
/// To a robot a moving part is solid exactly like terrain: its parts collide
/// with it, contact sensors read it, rangefinders see it, and a fragile part
/// touching it ends the attempt as a fall. Friction between a robot part and
/// a moving part is the product of the two coefficients.
///
/// Every attempt starts at time 0 with every moving part where it is drawn
/// and at rest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct MovingPart {
    /// Unique within the course, and stable across edits.
    pub id: u32,
    /// The part where it is at the start of an attempt, in course space.
    pub shape: MoverShape,
    /// Coulomb friction coefficient.
    pub friction: f32,
    pub motion: Motion,
}

/// How a [`MovingPart`] moves.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum Motion {
    /// A platform. It travels in a straight line, without turning, to
    /// `travel` away from where it is drawn and back, once every `period`
    /// seconds: at time `t` it is displaced by
    /// `travel × (1 − cos(2π · t / period)) / 2`, so it starts and turns
    /// round gently. Nothing can push it or slow it.
    Slide { travel: Vec2, period: f32 },
    /// Turns about `pivot`, a point fixed in the course, at a steady `speed`
    /// in rad/s (counter-clockwise positive). Nothing can push it or slow
    /// it.
    Turn { pivot: Vec2, speed: f32 },
    /// Swings freely about `pivot`, a point fixed in the course, moved by
    /// gravity and by whatever rests on it or pushes it: a seesaw, a
    /// trapdoor, a swinging gate. It collides with terrain and with other
    /// moving parts.
    Hinge {
        pivot: Vec2,
        /// Areal density, kg/m². Mass = density × shape area.
        density: f32,
        /// How far it may turn from where it is drawn (`min ≤ 0 ≤ max`,
        /// radians). `None` = all the way round.
        limits: Option<AngleLimits>,
        /// Resistance to turning, N·m·s/rad. May be 0.
        damping: f32,
    },
    /// Lies loose: it falls, rolls and slides, can be pushed and stood on,
    /// and collides with terrain and with other moving parts.
    Loose {
        /// Areal density, kg/m². Mass = density × shape area.
        density: f32,
    },
}

impl Motion {
    /// True for motions that follow a schedule and that nothing can push
    /// (`Slide`, `Turn`); false for the simulated ones (`Hinge`, `Loose`).
    pub fn is_scheduled(&self) -> bool {
        matches!(self, Motion::Slide { .. } | Motion::Turn { .. })
    }

    /// This motion reflected across the vertical axis x = 0.
    pub fn mirrored_x(&self) -> Motion {
        match *self {
            Motion::Slide { travel, period } => Motion::Slide {
                travel: travel.mirrored_x(),
                period,
            },
            Motion::Turn { pivot, speed } => Motion::Turn {
                pivot: pivot.mirrored_x(),
                speed: -speed,
            },
            Motion::Hinge {
                pivot,
                density,
                limits,
                damping,
            } => Motion::Hinge {
                pivot: pivot.mirrored_x(),
                density,
                limits: limits.map(|l| AngleLimits {
                    min: -l.max,
                    max: -l.min,
                }),
                damping,
            },
            Motion::Loose { density } => Motion::Loose { density },
        }
    }
}

impl MovingPart {
    /// This part reflected across the vertical axis x = 0.
    pub fn mirrored_x(&self) -> MovingPart {
        MovingPart {
            id: self.id,
            shape: self.shape.mirrored_x(),
            friction: self.friction,
            motion: self.motion.mirrored_x(),
        }
    }

    /// For a `Slide` or `Turn` part: where it is at time `t` seconds, as the
    /// transform `(x, y, angle)` that takes the part as drawn to its place
    /// (a point `p` of the drawn part is at `(x, y) + rotate(p, angle)`).
    /// `None` for `Hinge` and `Loose`, which are simulated.
    pub fn scheduled_transform(&self, t: f32) -> Option<(f32, f32, f32)> {
        match self.motion {
            Motion::Slide { travel, period } => {
                let s = 0.5 * (1.0 - (std::f32::consts::TAU * t / period).cos());
                Some((travel.x * s, travel.y * s, 0.0))
            }
            Motion::Turn { pivot, speed } => {
                let angle = speed * t;
                let (sin, cos) = angle.sin_cos();
                // The pivot stays put: origin = pivot − rotate(pivot, angle).
                Some((
                    pivot.x - (pivot.x * cos - pivot.y * sin),
                    pivot.y - (pivot.x * sin + pivot.y * cos),
                    angle,
                ))
            }
            Motion::Hinge { .. } | Motion::Loose { .. } => None,
        }
    }

    /// A box that holds the part wherever its schedule or its pivot can take
    /// it. For a `Loose` part it is only the box of the part as drawn.
    pub fn reach(&self) -> Aabb {
        let mut bb = self.shape.bounds();
        match self.motion {
            Motion::Slide { travel, .. } => {
                let moved = Aabb {
                    min: bb.min + travel,
                    max: bb.max + travel,
                };
                bb.union(&moved);
            }
            Motion::Turn { pivot, .. } | Motion::Hinge { pivot, .. } => {
                let far = self.shape.farthest_from(pivot);
                bb.include(Vec2::new(pivot.x - far, pivot.y - far));
                bb.include(Vec2::new(pivot.x + far, pivot.y + far));
            }
            Motion::Loose { .. } => {}
        }
        bb
    }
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
            movers: self.movers.iter().map(MovingPart::mirrored_x).collect(),
        }
    }

    /// Bounding box of terrain, start and goal. Moving parts are not
    /// included (see [`CourseSpec::bounds_with_movers`]), so a course's
    /// bounds do not depend on them.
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

    /// [`CourseSpec::bounds`] grown to hold every moving part's
    /// [`MovingPart::reach`].
    pub fn bounds_with_movers(&self) -> Aabb {
        let mut bb = self.bounds();
        for m in &self.movers {
            bb.union(&m.reach());
        }
        bb
    }

    pub fn point_count(&self) -> usize {
        self.terrain.iter().map(|pl| pl.points.len()).sum()
    }
}
