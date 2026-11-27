//! Minimal zero-dependency HTTP/1.1 keep-alive server (`TCP_NODELAY`), URL query parser,
//! and small safe JSON writer. Designed to sit behind Caddy/Nginx for TLS & gzip in production,
//! or run standalone locally on macOS/Linux.

use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, IoSlice, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

const MAX_CONNS: usize = 128;

pub struct Request {
    pub path: String,
    pub params: Vec<(String, String)>,
}

impl Request {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.params.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn get_all_usize(&self, key: &str) -> Vec<usize> {
        self.params.iter().filter(|(k, _)| k == key).filter_map(|(_, v)| v.parse().ok()).collect()
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.parse().ok()
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key)?.parse().ok()
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get(key)?.parse().ok()
    }
}

pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub cache_control: Option<&'static str>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn ok(content_type: &'static str, body: Vec<u8>) -> Self {
        Self { status: 200, content_type, cache_control: None, body }
    }

    pub fn cached(content_type: &'static str, cache_control: &'static str, body: Vec<u8>) -> Self {
        Self { status: 200, content_type, cache_control: Some(cache_control), body }
    }

    pub fn json(body: String) -> Self {
        Self::ok("application/json", body.into_bytes())
    }

    pub fn status(status: u16, msg: &str) -> Self {
        Self { status, content_type: "text/plain", cache_control: None, body: msg.as_bytes().to_vec() }
    }
}

/// Bind `addr` and serve HTTP/1.1 keep-alive connections with `TCP_NODELAY` and bounded concurrency
/// (caps active threads at `MAX_CONNS` and drops keep-alive under load to prevent OOM on tiny VPSs).
pub fn serve<F>(addr: &str, handler: F) -> io::Result<()>
where
    F: Fn(&Request) -> Response + Send + Sync + 'static,
{
    let listener = TcpListener::bind(addr)?;
    let handler = Arc::new(handler);
    let active = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let cur = active.fetch_add(1, Ordering::Relaxed) + 1;
        if cur > MAX_CONNS {
            active.fetch_sub(1, Ordering::Relaxed);
            drop(stream);
            continue;
        }
        let h = Arc::clone(&handler);
        let act = Arc::clone(&active);
        thread::spawn(move || {
            let _ = handle_connection(stream, &*h, &act);
            act.fetch_sub(1, Ordering::Relaxed);
        });
    }
    Ok(())
}

fn handle_connection<F: Fn(&Request) -> Response>(stream: TcpStream, handler: &F, active: &AtomicUsize) -> io::Result<()> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(8)));
    let mut writer = stream.try_clone()?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();

    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let mut parts = line.split_whitespace();
        let Some(method) = parts.next() else { break };
        let is_head = method.eq_ignore_ascii_case("HEAD");
        let Some(target) = parts.next() else { break };
        let req = parse_target(target);

        let mut close = active.load(Ordering::Relaxed) > MAX_CONNS / 2;
        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if line.to_ascii_lowercase().starts_with("connection:") && line.to_ascii_lowercase().contains("close") {
                close = true;
            }
        }

        let resp = handler(&req);
        let reason = match resp.status {
            200 => "OK",
            400 => "Bad Request",
            404 => "Not Found",
            _ => "Error",
        };
        let mut head = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\n",
            resp.status,
            reason,
            resp.content_type,
            resp.body.len(),
            if close { "close" } else { "keep-alive" },
        );
        if let Some(cc) = resp.cache_control {
            let _ = write!(head, "Cache-Control: {cc}\r\n");
        }
        head.push_str("\r\n");

        // Zero-copy vectored write (head + body in one writev syscall, zero buffer copy, TCP_NODELAY).
        // RFC 9110: HEAD responses carry Content-Length of the GET body but MUST send zero body bytes.
        let body: &[u8] = if is_head { &[] } else { &resp.body };
        write_all_vectored(&mut writer, head.as_bytes(), body)?;
        if close {
            break;
        }
    }
    Ok(())
}

fn write_all_vectored(w: &mut TcpStream, mut a: &[u8], mut b: &[u8]) -> io::Result<()> {
    while !a.is_empty() || !b.is_empty() {
        let n = if a.is_empty() {
            w.write(b)?
        } else if b.is_empty() {
            w.write(a)?
        } else {
            w.write_vectored(&[IoSlice::new(a), IoSlice::new(b)])?
        };
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "socket write zero"));
        }
        if n < a.len() {
            a = &a[n..];
        } else {
            let rem = n - a.len();
            a = &[];
            b = &b[rem..];
        }
    }
    Ok(())
}

fn parse_target(target: &str) -> Request {
    let (path, qs) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q),
        None => (target.to_string(), ""),
    };
    let mut params = Vec::new();
    if !qs.is_empty() {
        for pair in qs.split('&') {
            if pair.is_empty() { continue; }
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            params.push((percent_decode(k), percent_decode(v)));
        }
    }
    Request { path, params }
}

pub fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => { out.push(b' '); i += 1; }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((h << 4) | l);
                    i += 3;
                    continue;
                }
                out.push(b'%');
                i += 1;
            }
            c => { out.push(c); i += 1; }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Tiny zero-dependency JSON string builder with proper RFC 8259 string escaping.
pub struct JsonBuf(pub String);

impl JsonBuf {
    pub fn with_capacity(cap: usize) -> Self { Self(String::with_capacity(cap)) }
    pub fn raw(&mut self, s: &str) { self.0.push_str(s); }
    pub fn str(&mut self, s: &str) {
        self.0.push('"');
        for ch in s.chars() {
            match ch {
                '"' => self.0.push_str("\\\""),
                '\\' => self.0.push_str("\\\\"),
                '\n' => self.0.push_str("\\n"),
                '\r' => self.0.push_str("\\r"),
                '\t' => self.0.push_str("\\t"),
                c if (c as u32) < 0x20 => { let _ = write!(self.0, "\\u{:04x}", c as u32); }
                c => self.0.push(c),
            }
        }
        self.0.push('"');
    }
    pub fn finish(self) -> String { self.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_target_decodes_query_and_repeated_params() {
        let req = parse_target("/search_bin?text=bright%20red+car&p=42&p=99&minA=12.5");
        assert_eq!(req.path, "/search_bin");
        assert_eq!(req.get("text"), Some("bright red car"));
        assert_eq!(req.get_all_usize("p"), vec![42, 99]);
        assert_eq!(req.get_f32("minA"), Some(12.5));
        assert_eq!(req.get("missing"), None);
    }

    #[test]
    fn percent_decode_handles_utf8_and_invalid_escapes() {
        assert_eq!(percent_decode("t%C3%B6%C3%B6l%C3%B6+bay"), "töölö bay");
        assert_eq!(percent_decode("100%ZZ"), "100%ZZ");
    }
}
