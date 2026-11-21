/// Trait for keyboard input simulation.
pub trait Typer: Send + Sync {
    /// Type text as if from keyboard.
    fn type_text(&self, text: &str);
    /// Send backspace key presses.
    fn backspace(&self, count: usize);
    /// Send key combination(s) like "ctrl+c", "enter enter".
    fn send_keys(&self, keys_str: &str);
}

/// Trait for desktop notifications.
pub trait Notifier: Send + Sync {
    /// Show a notification. If persistent, it stays until manually closed.
    fn show(&self, message: &str, persistent: bool);
    /// Close the current notification.
    #[allow(dead_code)]
    fn close(&self);
}

enum NotifyOp {
    Show(String, bool),
    Close(std::sync::mpsc::Sender<()>),
}

/// Runs another notifier on its own thread so callers never wait for it.
///
/// notify-send blocks until the notification server answers. With no server
/// on the bus (e.g. swaync not running) D-Bus activation takes ~9 s to fail,
/// and doing that inside the message handler held back every transcription
/// behind it. `show` only queues; the worker skips straight to the newest
/// queued message. `close` waits briefly so shutdown can still dismiss the
/// popup, but never longer than CLOSE_WAIT.
pub struct QueuedNotifier {
    tx: std::sync::Mutex<std::sync::mpsc::Sender<NotifyOp>>,
}

const CLOSE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

impl QueuedNotifier {
    pub fn new(inner: Box<dyn Notifier>) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<NotifyOp>();
        std::thread::Builder::new()
            .name("notifier".into())
            .spawn(move || {
                while let Ok(mut op) = rx.recv() {
                    // Coalesce: only the newest queued request matters; a
                    // close supersedes any show queued before it.
                    while let NotifyOp::Show(..) = op {
                        match rx.try_recv() {
                            Ok(next) => op = next,
                            Err(_) => break,
                        }
                    }
                    match op {
                        NotifyOp::Show(msg, persistent) => inner.show(&msg, persistent),
                        NotifyOp::Close(ack) => {
                            inner.close();
                            let _ = ack.send(());
                        }
                    }
                }
            })
            .expect("spawn notifier thread");
        Self { tx: std::sync::Mutex::new(tx) }
    }
}

impl Notifier for QueuedNotifier {
    fn show(&self, message: &str, persistent: bool) {
        let _ = self.tx.lock().unwrap().send(NotifyOp::Show(message.to_string(), persistent));
    }

    fn close(&self) {
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        if self.tx.lock().unwrap().send(NotifyOp::Close(ack_tx)).is_ok() {
            let _ = ack_rx.recv_timeout(CLOSE_WAIT);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    struct Slow(Arc<Mutex<Vec<String>>>);
    impl Notifier for Slow {
        fn show(&self, message: &str, _persistent: bool) {
            std::thread::sleep(Duration::from_millis(300));
            self.0.lock().unwrap().push(message.to_string());
        }
        fn close(&self) {
            self.0.lock().unwrap().push("closed".into());
        }
    }

    #[test]
    fn show_never_blocks_and_coalesces() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let n = QueuedNotifier::new(Box::new(Slow(log.clone())));
        let start = Instant::now();
        n.show("a", true);
        std::thread::sleep(Duration::from_millis(50)); // worker picks up "a"
        n.show("b", true);
        n.show("c", true);
        assert!(start.elapsed() < Duration::from_millis(200));
        std::thread::sleep(Duration::from_millis(400)); // "a" done, "c" shown
        n.show("d", true);
        n.close(); // "d" is skipped: closing supersedes it
        assert_eq!(*log.lock().unwrap(), vec!["a", "c", "closed"]);
    }
}
