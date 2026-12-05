//! PulseAudio (pipewire-pulse) introspection in process through libpulse,
//! which the app already links for capture (no pactl).

use std::cell::RefCell;
use std::rc::Rc;

use anyhow::{bail, Result};
use libpulse_binding::callbacks::ListResult;
use libpulse_binding::context::{Context, FlagSet, State};
use libpulse_binding::mainloop::standard::{IterateResult, Mainloop};
use libpulse_binding::operation::State as OpState;

/// Runs `start` on a connected context and iterates until its operation ends.
fn with_context<T: 'static>(start: impl FnOnce(&Context, Rc<RefCell<T>>) -> libpulse_binding::operation::Operation<dyn FnMut(ListResult<&libpulse_binding::context::introspect::SourceInfo>)>, init: T) -> Result<T> {
    let mut ml = Mainloop::new().ok_or_else(|| anyhow::anyhow!("no PulseAudio main loop"))?;
    let mut ctx = Context::new(&ml, "whisper-typer").ok_or_else(|| anyhow::anyhow!("no PulseAudio context"))?;
    ctx.connect(None, FlagSet::NOFLAGS, None)?;
    loop {
        if let IterateResult::Quit(_) | IterateResult::Err(_) = ml.iterate(true) { bail!("PulseAudio went away"); }
        match ctx.get_state() {
            State::Ready => break,
            State::Failed | State::Terminated => bail!("PulseAudio/PipeWire isn't running"),
            _ => {}
        }
    }
    let out = Rc::new(RefCell::new(init));
    let op = start(&ctx, out.clone());
    while op.get_state() == OpState::Running {
        if let IterateResult::Quit(_) | IterateResult::Err(_) = ml.iterate(true) { bail!("PulseAudio went away"); }
    }
    ctx.disconnect();
    drop(op);
    Ok(Rc::try_unwrap(out).map_err(|_| anyhow::anyhow!("busy"))?.into_inner())
}

/// Every source: (name, sample rate), as `pactl list short sources`.
pub fn sources() -> Result<Vec<(String, u32)>> {
    with_context(|ctx, out| {
        ctx.introspect().get_source_info_list(move |r| {
            if let ListResult::Item(s) = r {
                let name = s.name.as_deref().unwrap_or("").to_string();
                out.borrow_mut().push((name, s.sample_spec.rate));
            }
        })
    }, Vec::new())
}

/// Whether the default source is muted (`pactl get-source-mute @DEFAULT_SOURCE@`).
pub fn default_source_muted() -> Result<bool> {
    with_context(|ctx, out| {
        ctx.introspect().get_source_info_by_name("@DEFAULT_SOURCE@", move |r| {
            if let ListResult::Item(s) = r { *out.borrow_mut() = s.mute; }
        })
    }, false)
}
