//! Static, two-sided, thick polyline terrain with a column index.
//!
//! # Geometry
//! Every polyline segment is a capsule of radius [`Terrain::radius`]: solid
//! from both sides, rounded at the ends. The union is decomposed into
//! **features** that partition the space around each polyline (its local
//! Voronoi regions):
//! - a *face* per segment, owning the points whose projection falls on the
//!   segment interior (with a 1 mm tolerance at bends, see below), with the
//!   normal perpendicular to the segment on the side of the query point;
//! - a *vertex cap* per polyline vertex that is a real corner, owning only
//!   the wedge of directions between the two adjacent segment normals on
//!   the convex side of the bend (a half-plane at polyline ends). Vertices
//!   whose segments are collinear (turn < 0.25°) get no cap at all.
//!
//! Contacts are generated per feature, so a part sliding over a vertex
//! between collinear segments only ever sees face normals: there is no
//! "ghost" normal from the cap of the next segment that would make it snag or
//! hop. Closed loops (first point repeated at the end) are joined at that
//! vertex; consecutive duplicate points are dropped.
//!
//! # Index
//! A uniform grid of vertical columns over x. Each column lists the features
//! whose (radius-inflated) bounding box overlaps it, with the box inline for
//! cheap rejection. Vertical faces, overhangs and loops simply share
//! columns; queries filter by y. Built once per course and shared (`Arc`)
//! by every world.

use crate::math::{Vec2, point_segment};

/// Face projection tolerance at bends, metres.
pub(crate) const FACE_TOL: f32 = 1e-3;
/// Vertices whose turn angle is below this (sine) are treated as flat.
const FLAT_SIN: f32 = 0.0044;
/// Angular slack (sine) of vertex-cap wedges, so that a query point exactly
/// on the border between a face region and a cap region is never lost.
pub(crate) const WEDGE_SLACK: f32 = 0.02;
/// Consecutive points closer than this are merged.
const DUP_DIST: f32 = 1e-5;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Face {
    pub a: Vec2,
    pub b: Vec2,
    /// Unit direction a → b.
    pub d: Vec2,
    /// `d.perp()`.
    pub n: Vec2,
    /// Accepted projection range along `d` (metres from `a`).
    pub t_lo: f32,
    pub t_hi: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Vertex {
    pub p: Vec2,
    /// Direction of the incoming segment (towards `p`), if any.
    pub d_in: Vec2,
    /// Direction of the outgoing segment (away from `p`), if any.
    pub d_out: Vec2,
    pub has_in: bool,
    pub has_out: bool,
}

impl Vertex {
    /// True if direction `u` (length `len`) lies in this cap's wedge.
    #[inline]
    pub fn owns(&self, u: Vec2, len: f32) -> bool {
        let slack = WEDGE_SLACK * len;
        (!self.has_in || u.dot(self.d_in) >= -slack) && (!self.has_out || u.dot(self.d_out) <= slack)
    }
}

/// Feature reference: index into `faces`, or `VERTEX_BIT | index` into `verts`.
pub(crate) const VERTEX_BIT: u32 = 1 << 31;

#[derive(Clone, Copy, Debug)]
struct Entry {
    min: Vec2,
    max: Vec2,
    feat: u32,
    first_col: u32,
    last_col: u32,
}

/// Why a terrain cannot be built.
#[derive(Debug, Clone, PartialEq)]
pub enum TerrainError {
    /// A point is NaN or infinite.
    NonFinitePoint,
    /// The radius is not a finite number > 0.
    BadRadius,
    /// No segment of non-zero length.
    Empty,
}

impl std::fmt::Display for TerrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TerrainError::NonFinitePoint => write!(f, "terrain has a non-finite point"),
            TerrainError::BadRadius => write!(f, "terrain radius must be finite and > 0"),
            TerrainError::Empty => write!(f, "terrain has no segment of non-zero length"),
        }
    }
}

impl std::error::Error for TerrainError {}

/// Immutable terrain geometry plus its spatial index. `Send + Sync`; share
/// one per course behind an `Arc`.
#[derive(Clone, Debug)]
pub struct Terrain {
    pub(crate) radius: f32,
    pub(crate) friction: f32,
    pub(crate) faces: Vec<Face>,
    pub(crate) verts: Vec<Vertex>,
    x0: f32,
    inv_w: f32,
    col_w: f32,
    ncols: u32,
    col_start: Vec<u32>,
    entries: Vec<Entry>,
    min: Vec2,
    max: Vec2,
}

impl Terrain {
    /// Builds terrain from polylines (each an open chain of points; repeat
    /// the first point at the end to close a loop) thickened by `radius`.
    /// Terrain friction is 1 (contact friction = part friction × terrain
    /// friction, Rapier's `Multiply` rule).
    pub fn new<P: AsRef<[Vec2]>>(polylines: &[P], radius: f32) -> Result<Terrain, TerrainError> {
        if !(radius.is_finite() && radius > 0.0) {
            return Err(TerrainError::BadRadius);
        }
        let mut faces: Vec<Face> = Vec::new();
        let mut verts: Vec<Vertex> = Vec::new();
        for pl in polylines {
            let raw = pl.as_ref();
            if raw.iter().any(|p| !p.is_finite()) {
                return Err(TerrainError::NonFinitePoint);
            }
            let mut pts: Vec<Vec2> = Vec::with_capacity(raw.len());
            for &p in raw {
                if pts.last().is_none_or(|&q: &Vec2| q.distance(p) >= DUP_DIST) {
                    pts.push(p);
                }
            }
            let mut closed = false;
            if pts.len() >= 4 && pts[0].distance(pts[pts.len() - 1]) < DUP_DIST {
                pts.pop();
                closed = true;
            }
            if pts.len() < 2 {
                continue;
            }
            let np = pts.len();
            let nseg = if closed { np } else { np - 1 };
            let base = faces.len();
            for k in 0..nseg {
                let a = pts[k];
                let b = pts[(k + 1) % np];
                let len = a.distance(b);
                let d = (b - a) * (1.0 / len);
                faces.push(Face {
                    a,
                    b,
                    d,
                    n: d.perp(),
                    t_lo: -FACE_TOL,
                    t_hi: len + FACE_TOL,
                });
            }
            #[allow(clippy::needless_range_loop)]
            for k in 0..np {
                let fin = if closed {
                    Some(base + (k + nseg - 1) % nseg)
                } else if k > 0 {
                    Some(base + k - 1)
                } else {
                    None
                };
                let fout = if closed || k < np - 1 { Some(base + k % nseg) } else { None };
                let d_in = fin.map_or(Vec2::ZERO, |f| faces[f].d);
                let d_out = fout.map_or(Vec2::ZERO, |f| faces[f].d);
                let flat = fin.is_some()
                    && fout.is_some()
                    && d_in.dot(d_out) > 0.0
                    && d_in.cross(d_out).abs() < FLAT_SIN;
                if flat {
                    // The incoming face keeps its tolerance past the vertex;
                    // the outgoing face starts just after it, so exactly one
                    // face owns every point (no duplicate contacts).
                    faces[fout.unwrap()].t_lo = FACE_TOL;
                } else {
                    verts.push(Vertex {
                        p: pts[k],
                        d_in,
                        d_out,
                        has_in: fin.is_some(),
                        has_out: fout.is_some(),
                    });
                }
            }
        }
        if faces.is_empty() {
            return Err(TerrainError::Empty);
        }

        // Bounds and column width.
        let mut min = Vec2::new(f32::INFINITY, f32::INFINITY);
        let mut max = Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut total_len = 0.0f64;
        for f in &faces {
            min = min.min(f.a).min(f.b);
            max = max.max(f.a).max(f.b);
            total_len += f.a.distance(f.b) as f64;
        }
        let r = Vec2::new(radius, radius);
        min -= r;
        max += r;
        let mean = (total_len / faces.len() as f64) as f32;
        let width = (max.x - min.x).max(1e-3);
        let mut col_w = (2.0 * mean).clamp(0.25, 8.0);
        const MAX_COLS: f32 = (1 << 20) as f32;
        if width / col_w > MAX_COLS {
            col_w = width / MAX_COLS;
        }
        let ncols = ((width / col_w).floor() as u32 + 1).max(1);
        let x0 = min.x;
        let inv_w = 1.0 / col_w;

        let mut t = Terrain {
            radius,
            friction: 1.0,
            faces,
            verts,
            x0,
            inv_w,
            col_w,
            ncols,
            col_start: Vec::new(),
            entries: Vec::new(),
            min,
            max,
        };

        // Feature boxes (inflated by the radius).
        let mut items: Vec<Entry> = Vec::with_capacity(t.faces.len() + t.verts.len());
        for (i, f) in t.faces.iter().enumerate() {
            let lo = f.a.min(f.b) - r;
            let hi = f.a.max(f.b) + r;
            items.push(Entry {
                min: lo,
                max: hi,
                feat: i as u32,
                first_col: t.col(lo.x),
                last_col: t.col(hi.x),
            });
        }
        for (i, v) in t.verts.iter().enumerate() {
            let lo = v.p - r;
            let hi = v.p + r;
            items.push(Entry {
                min: lo,
                max: hi,
                feat: VERTEX_BIT | i as u32,
                first_col: t.col(lo.x),
                last_col: t.col(hi.x),
            });
        }
        // CSR: count, prefix-sum, fill.
        let mut counts = vec![0u32; ncols as usize + 1];
        for e in &items {
            for c in e.first_col..=e.last_col {
                counts[c as usize] += 1;
            }
        }
        let mut start = vec![0u32; ncols as usize + 1];
        let mut acc = 0u32;
        for c in 0..ncols as usize {
            start[c] = acc;
            acc += counts[c];
        }
        start[ncols as usize] = acc;
        let mut fill = start.clone();
        let mut entries = vec![items[0]; acc as usize];
        for e in &items {
            for c in e.first_col..=e.last_col {
                entries[fill[c as usize] as usize] = *e;
                fill[c as usize] += 1;
            }
        }
        t.col_start = start;
        t.entries = entries;
        Ok(t)
    }

    /// Sets the terrain's friction coefficient (default 1).
    pub fn with_friction(mut self, friction: f32) -> Terrain {
        self.friction = if friction.is_finite() { friction.max(0.0) } else { 1.0 };
        self
    }

    /// Half-thickness of every segment, metres.
    pub fn radius(&self) -> f32 {
        self.radius
    }

    pub fn friction(&self) -> f32 {
        self.friction
    }

    /// Number of segments (after dropping duplicate points).
    pub fn segment_count(&self) -> usize {
        self.faces.len()
    }

    /// Number of vertex caps (real corners).
    pub fn corner_count(&self) -> usize {
        self.verts.len()
    }

    /// Bounding box of the thickened terrain `(min, max)`.
    pub fn bounds(&self) -> (Vec2, Vec2) {
        (self.min, self.max)
    }

    /// Column width of the index, metres.
    pub fn column_width(&self) -> f32 {
        self.col_w
    }

    #[inline]
    fn col(&self, x: f32) -> u32 {
        // NaN → 0 by Rust's saturating float-to-int casts; never panics.
        let c = ((x - self.x0) * self.inv_w).floor() as i64;
        c.clamp(0, self.ncols as i64 - 1) as u32
    }

    /// Calls `f(feature)` once for every feature whose inflated box overlaps
    /// the box `[min, max]`.
    #[inline]
    pub(crate) fn for_each_in_box(&self, min: Vec2, max: Vec2, mut f: impl FnMut(u32)) {
        let c0 = self.col(min.x);
        let c1 = self.col(max.x);
        for c in c0..=c1 {
            let s = self.col_start[c as usize] as usize;
            let e = self.col_start[c as usize + 1] as usize;
            for en in &self.entries[s..e] {
                if en.max.x < min.x || en.min.x > max.x || en.max.y < min.y || en.min.y > max.y {
                    continue;
                }
                // Report a feature spanning several columns only once.
                if c != en.first_col.max(c0) {
                    continue;
                }
                f(en.feat);
            }
        }
    }

    /// Casts a ray from `origin` along `dir` (any non-zero length) against
    /// the thickened terrain. Returns the distance to the first hit within
    /// `max_dist`, `Some(0.0)` if `origin` is inside the terrain, or `None`.
    pub fn ray_cast(&self, origin: Vec2, dir: Vec2, max_dist: f32) -> Option<f32> {
        let d = dir.normalize_or_zero();
        if !origin.is_finite() || d == Vec2::ZERO || !(max_dist >= 0.0) || !max_dist.is_finite() {
            return None;
        }
        let end = origin + d * max_dist;
        let c_start = self.col(origin.x);
        let c_end = self.col(end.x);
        let forward = c_end >= c_start;
        let mut best = max_dist;
        let mut hit = false;
        let mut c = c_start;
        loop {
            let s = self.col_start[c as usize] as usize;
            let e = self.col_start[c as usize + 1] as usize;
            let seg_end = origin + d * best;
            let rmin = origin.min(seg_end);
            let rmax = origin.max(seg_end);
            for en in &self.entries[s..e] {
                if en.feat & VERTEX_BIT != 0 {
                    continue; // caps are covered by the faces' rounded ends
                }
                if en.max.x < rmin.x || en.min.x > rmax.x || en.max.y < rmin.y || en.min.y > rmax.y {
                    continue;
                }
                let first = if forward {
                    en.first_col.max(c_start)
                } else {
                    en.last_col.min(c_start)
                };
                if c != first {
                    continue;
                }
                let f = &self.faces[en.feat as usize];
                if let Some(t) = ray_capsule(origin, d, f.a, f.b, self.radius, best)
                    && t <= best
                {
                    best = t;
                    hit = true;
                }
            }
            if c == c_end {
                break;
            }
            // Early out once the best hit lies within the columns visited.
            if hit {
                let hx = origin.x + d.x * best;
                let done = if forward {
                    hx <= self.x0 + (c + 1) as f32 * self.col_w
                } else {
                    hx >= self.x0 + c as f32 * self.col_w
                };
                if done {
                    break;
                }
            }
            if forward {
                c += 1;
            } else {
                c -= 1;
            }
        }
        if hit { Some(best) } else { None }
    }

    /// Distance from `p` to the thickened terrain surface (0 inside).
    /// Brute force over all segments; meant for tests and tools, not hot
    /// loops.
    pub fn distance(&self, p: Vec2) -> f32 {
        let mut best = f32::INFINITY;
        for f in &self.faces {
            best = best.min(point_segment(p, f.a, f.b).0);
        }
        (best - self.radius).max(0.0)
    }
}

/// Ray (unit `d`) against the capsule `ab` of radius `r`; first hit `t` in
/// `[0, tmax]`, 0 if the origin is inside.
#[inline]
pub(crate) fn ray_capsule(o: Vec2, d: Vec2, a: Vec2, b: Vec2, r: f32, tmax: f32) -> Option<f32> {
    let ab = b - a;
    let len2 = ab.length_squared();
    let (dist, _) = point_segment(o, a, b);
    if dist <= r {
        return Some(0.0);
    }
    let mut best = f32::INFINITY;
    if len2 > 0.0 {
        let len = len2.sqrt();
        let u = ab * (1.0 / len);
        let n = u.perp();
        let h0 = (o - a).dot(n);
        let dn = d.dot(n);
        if dn.abs() > 1e-12 {
            let side = if h0 >= 0.0 { r } else { -r };
            let t = (side - h0) / dn;
            if t >= 0.0 {
                let s = (o + d * t - a).dot(u);
                if (0.0..=len).contains(&s) {
                    best = t;
                }
            }
        }
    }
    for c in [a, b] {
        let m = o - c;
        let bq = m.dot(d);
        let cq = m.dot(m) - r * r;
        if bq > 0.0 {
            continue;
        }
        let disc = bq * bq - cq;
        if disc < 0.0 {
            continue;
        }
        let t = (-bq - disc.sqrt()).max(0.0);
        if t < best {
            best = t;
        }
    }
    if best <= tmax { Some(best) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f32, y: f32) -> Vec2 {
        Vec2::new(x, y)
    }

    #[test]
    fn collinear_vertices_have_no_caps() {
        let pts: Vec<Vec2> = (0..=100).map(|i| v(i as f32 * 0.1, 0.0)).collect();
        let t = Terrain::new(&[pts], 0.02).unwrap();
        assert_eq!(t.segment_count(), 100);
        assert_eq!(t.corner_count(), 2, "only the two ends");
    }

    #[test]
    fn closed_loop_and_duplicates() {
        let sq = vec![v(0.0, 0.0), v(1.0, 0.0), v(1.0, 0.0), v(1.0, 1.0), v(0.0, 1.0), v(0.0, 0.0)];
        let t = Terrain::new(&[sq], 0.02).unwrap();
        assert_eq!(t.segment_count(), 4);
        assert_eq!(t.corner_count(), 4);
        assert!(t.verts.iter().all(|c| c.has_in && c.has_out));
        assert!(matches!(Terrain::new(&[vec![v(1.0, 1.0), v(1.0, 1.0)]], 0.02), Err(TerrainError::Empty)));
        assert!(matches!(Terrain::new(&[vec![v(f32::NAN, 1.0), v(1.0, 1.0)]], 0.02), Err(TerrainError::NonFinitePoint)));
    }

    #[test]
    fn rays() {
        let t = Terrain::new(&[vec![v(-10.0, 0.0), v(10.0, 0.0)], vec![v(2.0, 0.0), v(2.0, 3.0)]], 0.02).unwrap();
        let down = t.ray_cast(v(0.0, 1.0), v(0.0, -1.0), 5.0).unwrap();
        assert!((down - 0.98).abs() < 1e-5, "{down}");
        let fwd = t.ray_cast(v(0.0, 1.0), v(1.0, 0.0), 5.0).unwrap();
        assert!((fwd - 1.98).abs() < 1e-5, "{fwd}");
        assert_eq!(t.ray_cast(v(0.0, 1.0), v(1.0, 0.0), 1.0), None);
        assert_eq!(t.ray_cast(v(0.0, 1.0), v(0.0, 1.0), 10.0), None);
        let back = t.ray_cast(v(5.0, 1.0), v(-1.0, 0.0), 10.0).unwrap();
        assert!((back - 2.98).abs() < 1e-5, "{back}");
        // Over the wall top: hits the rounded cap.
        let cap = t.ray_cast(v(2.0, 5.0), v(0.0, -1.0), 10.0).unwrap();
        assert!((cap - 1.98).abs() < 1e-5, "{cap}");
        assert_eq!(t.ray_cast(v(0.0, 0.01), v(1.0, 0.0), 1.0), Some(0.0), "inside");
        assert_eq!(t.ray_cast(v(f32::NAN, 0.0), v(1.0, 0.0), 1.0), None);
    }

    #[test]
    fn long_rays_across_many_columns_match_brute_force() {
        let mut pts = Vec::new();
        let mut s = 7u32;
        for i in 0..400 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            pts.push(v(i as f32 * 0.37, ((s >> 8) as f32 / (1u32 << 24) as f32) * 0.5));
        }
        let t = Terrain::new(&[pts.clone()], 0.02).unwrap();
        for k in 0..200 {
            let o = v(k as f32 * 0.7, 2.0 + (k % 5) as f32 * 0.3);
            let ang = -0.1 - (k % 13) as f32 * 0.22;
            let d = v(ang.cos(), ang.sin());
            let got = t.ray_cast(o, d, 30.0);
            let mut want: Option<f32> = None;
            for w in pts.windows(2) {
                if let Some(h) = ray_capsule(o, d, w[0], w[1], 0.02, 30.0) {
                    want = Some(want.map_or(h, |b: f32| b.min(h)));
                }
            }
            match (got, want) {
                (Some(a), Some(b)) => assert!((a - b).abs() < 1e-4, "{k}: {a} vs {b}"),
                (None, None) => {}
                _ => panic!("{k}: {got:?} vs {want:?}"),
            }
        }
    }
}
