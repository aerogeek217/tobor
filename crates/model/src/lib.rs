//! Shared data model and wire protocol for Tobor.
//!
//! This crate is the contract between the simulator, the trainer, the server
//! and the web front end. TypeScript definitions for every `#[ts(export)]` type
//! are generated into `web/src/protocol/` by `cargo test -p tobor-model`.
//!
//! Conventions used everywhere:
//! - Units: metres, kilograms, seconds, radians. +y is up. Gravity is −9.81.
//! - Angles are counter-clockwise positive.
//! - JSON field names are `snake_case`; enums are internally tagged by `type`.
//! - Ids (`PartId`, `JointId`, `SensorId`) are unique within one robot and are
//!   stable across edits. Order in the `Vec`s is significant: it fixes the
//!   order of brain inputs and outputs (see [`layout`]).

pub mod course;
pub mod geom;
pub mod layout;
pub mod limits;
pub mod protocol;
pub mod robot;
pub mod search;
pub mod train;
pub mod validate;

pub use course::*;
pub use geom::*;
pub use layout::*;
pub use protocol::*;
pub use robot::*;
pub use search::*;
pub use train::*;
pub use validate::*;
