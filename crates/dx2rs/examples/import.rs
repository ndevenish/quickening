fn main() {
    let p = std::env::args().nth(1).unwrap();
    let l = dx2rs::format::open(std::path::Path::new(&p))
        .unwrap()
        .experiments()
        .unwrap();
    println!("{}", dx2rs::serialize::to_string(&l).unwrap());
}
