use std::path::Path;

use shapeic_mna::mna::mna;
use shapeic_mna::numeric::{PreparedNumericMna};

fn main() {let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let spice_dir = manifest.join("examples/spice") ;
    let output_dir = manifest.join("examples/outputs");

    let system = mna(
        &spice_dir,
        &output_dir,
        "r_divider"
    ).unwrap();

    println!("{:?}", system.x);
    println!("{}", system.a);
    println!("{:?}", system.nodes);

    let mut electrical_mna = PreparedNumericMna::new(
        &system,
        &["r"]
    ).unwrap();

    let electrical_system = electrical_mna.instantiate(&[100.0]).unwrap();
    let v1 = electrical_system.solve_node(0.0, "VOUT").unwrap().unwrap();

    println!("{}", v1);

}
