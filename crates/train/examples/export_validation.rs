//! Writes a run's validation courses as saved courses (one JSON file each,
//! id `val-NN`, role `train`), so a brain can practise on one of them alone.
//!
//! `cargo run --release -p tobor-train --example export_validation -- CHECKPOINT OUT_DIR [INDEX,...]`

use tobor_model::CourseRole;
use tobor_train::{Checkpoint, validation_params};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cp: Checkpoint = serde_json::from_str(&std::fs::read_to_string(&args[0]).unwrap()).unwrap();
    let out = std::path::Path::new(&args[1]);
    let only: Option<Vec<usize>> = args.get(2).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect());
    for (i, p) in validation_params(cp.robot(), cp.config()).iter().enumerate() {
        if only.as_ref().is_some_and(|o| !o.contains(&i)) {
            continue;
        }
        let mut c = tobor_terrain::generate(p);
        c.id = format!("val-{i:02}");
        c.name = format!("Validation course v{i} (difficulty {:.2})", p.difficulty);
        c.role = CourseRole::Train;
        let dir = out.join(&c.id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{}.json", c.id)), serde_json::to_string_pretty(&c).unwrap()).unwrap();
    }
}
