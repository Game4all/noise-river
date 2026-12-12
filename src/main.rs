mod app;
mod flow;
mod gfx;
mod ui;

use app::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut app_context: ApplicationContext = ApplicationContext::default();
    run_app(&mut app_context)
}
