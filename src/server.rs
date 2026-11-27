//! Minimal HTTP/1.1 + server-sent-events transport for token streaming.
//!
//! Hand-written on `std::net` only (no external crates, no unsafe). One thread
//! per connection; all reads and writes are bounded and non-panicking on
//! malformed input.
#![forbid(unsafe_code)]

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

/// One generation request, decoded from the `/generate` query string.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

/// Bind `addr` and serve forever.
pub fn serve<F>(addr: &str, handler: F) -> Result<(), String>
where
    F: Fn(GenerateRequest, &mut dyn FnMut(u32)) -> Result<(), String> + Send + Sync + 'static,
{
    let listener = TcpListener::bind(addr)
        .map_err(|e| format!("failed to bind {addr}: {e}"))?;
    serve_with_listener(listener, handler)
}

/// Serve on an already-bound listener (used by tests and custom socket setups).
pub fn serve_with_listener<F>(listener: TcpListener, handler: F) -> Result<(), String>
where
    F: Fn(GenerateRequest, &mut dyn FnMut(u32)) -> Result<(), String> + Send + Sync + 'static,
{
    let handler = Arc::new(handler);
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let h = Arc::clone(&handler);
                thread::spawn(move || handle_connection(stream, h));
            }
            Err(e) => eprintln!("tiny-infer: accept failed: {e}"),
        }
    }
    Ok(())
}

const MAX_HEADER_BYTES: usize = 64 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(30);

fn handle_connection<F>(mut stream: TcpStream, handler: Arc<F>)
where
    F: Fn(GenerateRequest, &mut dyn FnMut(u32)) -> Result<(), String> + Send + Sync + 'static,
{
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    let header = match read_header(&mut stream) {
        Ok(h) => h,
        Err(msg) => {
            let _ = write_error(&mut stream, "400 Bad Request", &msg);
            return;
        }
    };

    match parse_route(&header) {
        Route::Generate(req) => stream_generate(&mut stream, req, handler.as_ref()),
        Route::NotFound => {
            let _ = write_error(&mut stream, "404 Not Found", "not found");
        }
        Route::BadRequest(msg) => {
            let _ = write_error(&mut stream, "400 Bad Request", &msg);
        }
    }
}

/// Read up to and including the first `\r\n\r\n`, with a hard size cap.
fn read_header(stream: &mut TcpStream) -> Result<String, String> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("could not read request: {e}"))?;
        if n == 0 {
            return if buf.is_empty() {
                Err("empty request".to_string())
            } else {
                Err("incomplete request header".to_string())
            };
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            buf.truncate(pos + 4);
            return String::from_utf8(buf)
                .map_err(|_| "request header is not valid UTF-8".to_string());
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err("request header too large".to_string());
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

enum Route {
    Generate(GenerateRequest),
    NotFound,
    BadRequest(String),
}

fn parse_route(header: &str) -> Route {
    let request_line = header.split("\r\n").next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("");
    let version = parts.next().unwrap_or("");
    if method != "GET" {
        return Route::BadRequest("only GET is supported".to_string());
    }
    if !version.starts_with("HTTP/") {
        return Route::BadRequest("malformed request line".to_string());
    }

    let (path, query) = match target.find('?') {
        Some(i) => (&target[..i], &target[i + 1..]),
        None => (target, ""),
    };
    if path != "/generate" {
        return Route::NotFound;
    }

    match parse_generate_request(query) {
        Ok(req) => Route::Generate(req),
        Err(msg) => Route::BadRequest(msg),
    }
}

/// `prompt` is required; numeric fields take CLI-matching defaults when absent.
/// Broken percent-encoding or an invalid numeric value makes the request a 400.
fn parse_generate_request(query: &str) -> Result<GenerateRequest, String> {
    let mut prompt = None;
    let mut max_tokens = 64usize;
    let mut temperature = 0.8f32;
    let mut top_p = 0.9f32;
    let mut seed = 42u64;

    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair
            .split_once('=')
            .ok_or_else(|| format!("query parameter '{pair}' has no value"))?;
        let key = percent_decode(key)?;
        let value = percent_decode(value)?;
        match key.as_str() {
            "prompt" => prompt = Some(value),
            "max_tokens" => {
                max_tokens = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid max_tokens: '{value}'"))?;
            }
            "temperature" => {
                temperature = parse_finite_f32(&value, "temperature")?;
            }
            "top_p" => {
                top_p = parse_finite_f32(&value, "top_p")?;
            }
            "seed" => {
                seed = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid seed: '{value}'"))?;
            }
            _ => {} // ignore unknown keys, keep the endpoint forward-compatible
        }
    }

    let prompt = prompt.ok_or_else(|| "missing required query parameter 'prompt'".to_string())?;
    Ok(GenerateRequest {
        prompt,
        max_tokens,
        temperature,
        top_p,
        seed,
    })
}

fn parse_finite_f32(value: &str, field: &str) -> Result<f32, String> {
    let parsed = value
        .parse::<f32>()
        .map_err(|_| format!("invalid {field}: '{value}'"))?;
    if parsed.is_finite() {
        Ok(parsed)
    } else {
        Err(format!("invalid {field}: '{value}' is not finite"))
    }
}

/// Percent-decode a query component: `%XX` -> byte, `+` -> space.
fn percent_decode(s: &str) -> Result<String, String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err("incomplete percent-escape".to_string());
                }
                let hi = hex_value(bytes[i + 1])
                    .ok_or_else(|| "invalid percent-escape".to_string())?;
                let lo = hex_value(bytes[i + 2])
                    .ok_or_else(|| "invalid percent-escape".to_string())?;
                out.push(hi << 4 | lo);
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| "query component is not UTF-8".to_string())
}

fn hex_value(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn write_error(stream: &mut TcpStream, status: &str, body: &str) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn stream_generate<F>(stream: &mut TcpStream, req: GenerateRequest, handler: &F)
where
    F: Fn(GenerateRequest, &mut dyn FnMut(u32)) -> Result<(), String>,
{
    const HEADERS: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if stream.write_all(HEADERS.as_bytes()).is_err() {
        return;
    }

    let (writable, result) = {
        let mut writable = true;
        let mut emit = |token: u32| {
            if !writable {
                return;
            }
            let line = format!("data: {{\"token_id\":{token}}}\n\n");
            if stream.write_all(line.as_bytes()).is_err() {
                writable = false;
            }
        };
        let result = handler(req, &mut emit);
        (writable, result)
    };

    match result {
        Ok(()) => {
            if writable {
                let _ = stream.write_all(b"data: [DONE]\n\n");
            }
        }
        Err(msg) => {
            if writable {
                let line = format!("event: error\ndata: \"{}\"\n\n", json_escape(&msg));
                let _ = stream.write_all(line.as_bytes());
            }
        }
    }
    let _ = stream.flush();
}

/// Escape a handler error for a JSON string SSE payload.
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn spawn_server<F>(handler: F) -> SocketAddr
    where
        F: Fn(GenerateRequest, &mut dyn FnMut(u32)) -> Result<(), String>
            + Send
            + Sync
            + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local address");
        thread::spawn(move || {
            let _ = serve_with_listener(listener, handler);
        });
        addr
    }

    fn connect(addr: SocketAddr) -> TcpStream {
        let stream = TcpStream::connect(addr).expect("connect to test server");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .expect("set write timeout");
        stream
    }

    fn read_all(stream: &mut TcpStream) -> String {
        let mut out = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => out.extend_from_slice(&chunk[..n]),
                Err(e) => panic!("read failed: {e}"),
            }
            if out.windows(6).any(|w| w == b"[DONE]") {
                break;
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    #[test]
    fn streams_encoded_tokens_then_done() {
        let addr = spawn_server(|_req, emit| {
            emit(10);
            emit(20);
            Ok(())
        });
        let mut stream = connect(addr);
        let request = "GET /generate?prompt=hello%20world&max_tokens=2&temperature=0.8&top_p=0.9&seed=42 HTTP/1.1\r\nHost: localhost\r\n\r\n";
        stream
            .write_all(request.as_bytes())
            .expect("send request");
        let response = read_all(&mut stream);

        assert!(
            response.starts_with("HTTP/1.1 200 OK\r\n"),
            "bad status line: {response:?}"
        );
        assert!(response.contains("Content-Type: text/event-stream"));
        assert!(response.contains("Cache-Control: no-cache"));
        assert!(response.contains("Connection: close"));
        assert!(response.contains("data: {\"token_id\":10}\n\n"));
        assert!(response.contains("data: {\"token_id\":20}\n\n"));
        assert!(response.contains("data: [DONE]\n\n"));
    }

    #[test]
    fn unknown_path_is_404() {
        let addr = spawn_server(|_req, _emit| Ok(()));
        let mut stream = connect(addr);
        stream
            .write_all(b"GET /nope HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("send request");
        let response = read_all(&mut stream);
        assert!(response.starts_with("HTTP/1.1 404 Not Found\r\n"));
    }

    #[test]
    fn malformed_query_is_400() {
        let addr = spawn_server(|_req, _emit| Ok(()));
        let mut stream = connect(addr);
        stream
            .write_all(b"GET /generate?max_tokens=oops HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("send request");
        let response = read_all(&mut stream);
        assert!(response.starts_with("HTTP/1.1 400 Bad Request\r\n"));
    }

    #[test]
    fn missing_prompt_is_400() {
        let addr = spawn_server(|_req, _emit| Ok(()));
        let mut stream = connect(addr);
        stream
            .write_all(b"GET /generate?max_tokens=1 HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("send request");
        let response = read_all(&mut stream);
        assert!(response.starts_with("HTTP/1.1 400 Bad Request\r\n"));
    }

    #[test]
    fn handler_error_is_streamed_as_sse_error() {
        let addr = spawn_server(|_req, emit| {
            emit(7);
            Err("bad \"thing\" \\ here".to_string())
        });
        let mut stream = connect(addr);
        stream
            .write_all(b"GET /generate?prompt=x HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .expect("send request");
        let response = read_all(&mut stream);
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(response.contains("data: {\"token_id\":7}\n\n"));
        assert!(response.contains("event: error\ndata: \"bad \\\"thing\\\" \\\\ here\"\n\n"));
        assert!(!response.contains("[DONE]"));
    }

    #[test]
    fn percent_decoding_handles_plus_and_escapes() {
        assert_eq!(percent_decode("a+b%20c").unwrap(), "a b c");
        assert_eq!(percent_decode("%E2%9C%93").unwrap(), "\u{2713}");
        assert!(percent_decode("%ZZ").is_err());
        assert!(percent_decode("%2").is_err());
    }
}
