use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tracing::{info, warn};

use super::platform::{Notifier, Typer};

/// Linux keyboard scan codes for ydotool (input-event-codes.h).
pub(crate) fn key_codes() -> HashMap<&'static str, u16> {
    HashMap::from([
        // Special keys
        ("escape", 1), ("esc", 1),
        ("backspace", 14), ("back", 14),
        ("tab", 15),
        ("enter", 28), ("return", 28),
        ("space", 57),
        ("delete", 111), ("del", 111),
        // Modifiers
        ("ctrl", 29), ("control", 29), ("leftctrl", 29),
        ("shift", 42), ("leftshift", 42),
        ("alt", 56), ("leftalt", 56),
        ("super", 125), ("meta", 125), ("windows", 125), ("win", 125),
        ("rightctrl", 97), ("rightshift", 54), ("rightalt", 100),
        // Navigation
        ("home", 102), ("end", 107),
        ("pageup", 104), ("pgup", 104),
        ("pagedown", 109), ("pgdn", 109),
        ("up", 103), ("down", 108), ("left", 105), ("right", 106),
        ("insert", 110), ("ins", 110),
        // Function keys
        ("f1", 59), ("f2", 60), ("f3", 61), ("f4", 62), ("f5", 63), ("f6", 64),
        ("f7", 65), ("f8", 66), ("f9", 67), ("f10", 68), ("f11", 87), ("f12", 88),
        // Numbers (top row)
        ("1", 2), ("2", 3), ("3", 4), ("4", 5), ("5", 6),
        ("6", 7), ("7", 8), ("8", 9), ("9", 10), ("0", 11),
        // Letters
        ("a", 30), ("b", 48), ("c", 46), ("d", 32), ("e", 18), ("f", 33), ("g", 34),
        ("h", 35), ("i", 23), ("j", 36), ("k", 37), ("l", 38), ("m", 50), ("n", 49),
        ("o", 24), ("p", 25), ("q", 16), ("r", 19), ("s", 31), ("t", 20), ("u", 22),
        ("v", 47), ("w", 17), ("x", 45), ("y", 21), ("z", 44),
        // Punctuation
        ("minus", 12), ("equal", 13), ("equals", 13),
        ("leftbracket", 26), ("rightbracket", 27),
        ("semicolon", 39), ("apostrophe", 40), ("quote", 40),
        ("grave", 41), ("backslash", 43),
        ("comma", 51), ("period", 52), ("dot", 52), ("slash", 53),
    ])
}

/// Parse a combo like "ctrl+shift+z" into evdev key codes. Returns None (and
/// logs) if any part is unknown or the combo is empty.
pub(crate) fn parse_combo(codes: &HashMap<&'static str, u16>, combo: &str) -> Option<Vec<u16>> {
    let mut out = Vec::new();
    for part in combo.split('+') {
        let part = part.trim().trim_end_matches(|c: char| ".,!?".contains(c));
        match codes.get(part) {
            Some(&code) => out.push(code),
            None => {
                warn!("Unknown key: {part}");
                return None;
            }
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// An ASCII character's key on a US layout: (evdev code, needs Shift).
fn ascii_key(ch: char) -> Option<(u16, bool)> {
    const ROW: &str = "1234567890";
    const SHIFTED: &str = "!@#$%^&*()";
    let letters = "qwertyuiopasdfghjklzxcvbnm";
    let letter_codes = [16u16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30, 31, 32, 33, 34, 35, 36, 37, 38, 44, 45, 46, 47, 48, 49, 50];
    if let Some(i) = letters.find(ch.to_ascii_lowercase()) {
        return Some((letter_codes[i], ch.is_ascii_uppercase()));
    }
    if let Some(i) = ROW.find(ch) { return Some((2 + i as u16, false)); }
    if let Some(i) = SHIFTED.find(ch) { return Some((2 + i as u16, true)); }
    Some(match ch {
        ' ' => (57, false), '\n' => (28, false), '\t' => (15, false),
        '-' => (12, false), '_' => (12, true), '=' => (13, false), '+' => (13, true),
        '[' => (26, false), '{' => (26, true), ']' => (27, false), '}' => (27, true),
        ';' => (39, false), ':' => (39, true), '\'' => (40, false), '"' => (40, true),
        '`' => (41, false), '~' => (41, true), '\\' => (43, false), '|' => (43, true),
        ',' => (51, false), '<' => (51, true), '.' => (52, false), '>' => (52, true),
        '/' => (53, false), '?' => (53, true),
        _ => return None,
    })
}

/// Keyboard input through ydotoold's socket (Linux/Wayland), in process.
pub struct YdotoolTyper {
    socket_path: String,
    dry_run: bool,
    key_delay: u32,
    key_hold: u32,
    codes: HashMap<&'static str, u16>,
}

impl YdotoolTyper {
    pub fn new(socket_path: Option<String>, dry_run: bool, key_delay: u32, key_hold: u32) -> Self {
        let socket_path = socket_path
            .or_else(|| std::env::var("YDOTOOL_SOCKET").ok())
            .unwrap_or_else(|| "/run/ydotoold/socket".into());
        Self {
            socket_path,
            dry_run,
            key_delay,
            key_hold,
            codes: key_codes(),
        }
    }

    /// Sends input events to ydotoold's socket in process (no ydotool
    /// CLI): each key event a `struct input_event`, followed by a SYN.
    /// `keys`: (code, pressed).
    fn send_events(&self, keys: &[(u16, bool)]) {
        if self.dry_run {
            info!("[DRY RUN] Would send {} key events to ydotoold", keys.len());
            return;
        }
        let sock = match std::os::unix::net::UnixDatagram::unbound() {
            Ok(s) => s,
            Err(e) => { warn!("ydotoold: {e}"); return; }
        };
        if let Err(e) = sock.connect(&self.socket_path) {
            warn!("ydotoold isn't answering at {}: {e}", self.socket_path);
            return;
        }
        let event = |ty: u16, code: u16, value: i32| -> [u8; 24] {
            let mut b = [0u8; 24];
            b[16..18].copy_from_slice(&ty.to_ne_bytes());
            b[18..20].copy_from_slice(&code.to_ne_bytes());
            b[20..24].copy_from_slice(&value.to_ne_bytes());
            b
        };
        for (i, &(code, down)) in keys.iter().enumerate() {
            let _ = sock.send(&event(1, code, down as i32)); // EV_KEY
            let _ = sock.send(&event(0, 0, 0)); // EV_SYN / SYN_REPORT
            let ms = if down { self.key_hold } else if i + 1 < keys.len() { self.key_delay } else { 0 };
            if ms > 0 { std::thread::sleep(Duration::from_millis(ms as u64)); }
        }
    }

    fn send_key_combo(&self, combo: &str) {
        let combo = combo.to_lowercase();
        let combo = combo.trim_end_matches(|c| ".,!?".contains(c));
        let Some(codes) = parse_combo(&self.codes, combo) else {
            return;
        };

        info!("Sending keys: {combo}");

        let mut keys: Vec<(u16, bool)> = codes.iter().map(|&c| (c, true)).collect();
        keys.extend(codes.iter().rev().map(|&c| (c, false)));
        self.send_events(&keys);
    }
}

impl Typer for YdotoolTyper {
    fn type_text(&self, text: &str) {
        if text.is_empty() {
            return;
        }
        info!("Typing: {text:?}");
        // ydotool type's US layout: each ASCII character as its key, Shift
        // where it needs it; others can't be typed this way (as with ydotool).
        let mut keys = Vec::new();
        for ch in text.chars() {
            match ascii_key(ch) {
                Some((code, shift)) => {
                    if shift { keys.push((42, true)); }
                    keys.push((code, true));
                    keys.push((code, false));
                    if shift { keys.push((42, false)); }
                }
                None => warn!("can't type {ch:?} through ydotoold"),
            }
        }
        self.send_events(&keys);
    }

    fn backspace(&self, count: usize) {
        if count == 0 {
            return;
        }
        let keys: Vec<(u16, bool)> = (0..count).flat_map(|_| [(14, true), (14, false)]).collect();
        self.send_events(&keys);
    }

    fn send_keys(&self, keys_str: &str) {
        let sequences: Vec<&str> = keys_str.split_whitespace().collect();
        for combo in sequences {
            self.send_key_combo(combo);
        }
    }
}

/// Notification ID file path for cleanup.
fn notification_id_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(home)
        .join(".cache")
        .join("whisper-typer")
        .join("notification_id")
}

/// Plasma can lose track of a popup that is replaced or closed while it is
/// still appearing: the original popup stays on screen with its first text
/// and nothing can dismiss it. This is most likely when another app's popup
/// (e.g. the RemoteDesktop portal's) arrives at the same moment. Never touch
/// a popup until it has been on screen this long.
const POPUP_SETTLE: Duration = Duration::from_millis(750);

const NOTIFY_ICON: &str = "audio-input-microphone";

/// Desktop notifications over D-Bus (freedesktop).
pub struct LinuxNotifier {
    /// Current notification id and when its popup was first shown.
    state: Mutex<Option<(u32, Instant)>>,
}

impl LinuxNotifier {
    pub fn new() -> Self {
        // Always start with a fresh popup; never --replace-id an id saved by
        // a previous run. Plasma recycles ids (its counter restarts with
        // plasmashell and skips nothing that was replaced), so an old id may
        // now be another app's live popup, and replacing it hijacks that
        // popup: our text under its icon, stuck on screen.
        Self {
            state: Mutex::new(None),
        }
    }
}

/// Block until a popup shown at `shown_at` has had time to settle.
fn wait_for_settle(shown_at: Instant) {
    let elapsed = shown_at.elapsed();
    if elapsed < POPUP_SETTLE {
        std::thread::sleep(POPUP_SETTLE - elapsed);
    }
}

/// org.freedesktop.Notifications.Notify (replacing `replaces` when not 0);
/// the id. In process over zbus, on a small runtime of its own (called from
/// plain threads).
fn notify_call(message: &str, replaces: u32, expire: i32) -> Option<u32> {
    let rt = notify_runtime()?;
    rt.block_on(async {
        let c = zbus::Connection::session().await.ok()?;
        let hints: HashMap<&str, zbus::Variant> = HashMap::new();
        let m = c.call_method(Some("org.freedesktop.Notifications"), "/org/freedesktop/Notifications",
            Some("org.freedesktop.Notifications"), "Notify",
            &("Whisper Typer", replaces, NOTIFY_ICON, message, "", Vec::<&str>::new(), hints, expire)).await.ok()?;
        m.body().deserialize::<u32>().ok()
    })
}

fn notify_close(id: u32) {
    let Some(rt) = notify_runtime() else { return };
    rt.block_on(async {
        if let Ok(c) = zbus::Connection::session().await {
            let _ = c.call_method(Some("org.freedesktop.Notifications"), "/org/freedesktop/Notifications",
                Some("org.freedesktop.Notifications"), "CloseNotification", &(id,)).await;
        }
    });
}

fn notify_runtime() -> Option<&'static tokio::runtime::Runtime> {
    static RT: std::sync::OnceLock<Option<tokio::runtime::Runtime>> = std::sync::OnceLock::new();
    RT.get_or_init(|| tokio::runtime::Builder::new_current_thread().enable_all().build().ok()).as_ref()
}

impl Notifier for LinuxNotifier {
    fn show(&self, message: &str, persistent: bool) {
        let mut state = self.state.lock().unwrap();
        let mut shown_at = Instant::now();
        let mut replaces = 0;
        if let Some((id, prev_shown_at)) = *state {
            wait_for_settle(prev_shown_at);
            replaces = id;
            // Replacing keeps the same popup; its settle time still counts.
            shown_at = prev_shown_at;
        }
        if let Some(id) = notify_call(message, replaces, if persistent { 0 } else { -1 }) {
            // A different id means a fresh popup was created.
            if state.map(|(old, _)| old) != Some(id) {
                shown_at = Instant::now();
            }
            *state = Some((id, shown_at));
            let id_path = notification_id_path();
            let _ = std::fs::create_dir_all(id_path.parent().unwrap());
            let _ = std::fs::write(&id_path, id.to_string());
        }
    }

    fn close(&self) {
        let mut state = self.state.lock().unwrap();
        if let Some((id, shown_at)) = *state {
            wait_for_settle(shown_at);
            // Belt and braces: replace with a near-instant expiry first, so
            // the popup clears on its own even if the explicit close is lost.
            let _ = notify_call("Stopped", id, 1);
            notify_close(id);
            *state = None;
        }
        let _ = std::fs::remove_file(notification_id_path());
    }
}
