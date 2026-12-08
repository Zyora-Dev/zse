//! An OpenAI-compatible HTTP surface.
//!
//! Hand-rolled, like everything else here. The subset a client actually
//! needs is small: parse a request line and headers, read a
//! Content-Length body, answer with JSON or with `text/event-stream`.
//! Pulling in a web framework for that would break the project's one
//! standing rule for no benefit.
//!
//! Endpoints:
//!
//! ```text
//!   POST /v1/chat/completions   messages -> a reply
//!   POST /v1/completions        prompt   -> a continuation
//!   GET  /v1/models             what this process is serving
//!   GET  /health
//! ```
//!
//! `"stream": true` switches either completion endpoint to
//! server-sent events, one chunk per token, terminated by `[DONE]`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::Sender;

/// What a client asked for.
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    /// Token ids that end the sequence.
    pub stop: Vec<u32>,
    /// Where the generated tokens go. None for fire-and-forget.
    pub reply: Option<Sender<Event>>,
}

/// One thing the engine has to say about a sequence.
///
/// The engine publishes a `Token` the step it is sampled and `Done`
/// when the sequence retires, so a streaming client sees a token as
/// soon as the GPU has produced it rather than at the end. A
/// non-streaming client collects `Token`s until `Done` and answers
/// once, which is the same bytes as before over a different channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Token(u32),
    Done,
}

/// One parsed HTTP request.
struct Http {
    method: String,
    path: String,
    body: String,
}

fn read_request(stream: &mut TcpStream) -> Option<Http> {
    let mut r = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    r.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();

    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).ok()? == 0 {
            break;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some(v) = h.strip_prefix("Content-Length:") {
            len = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = h.strip_prefix("content-length:") {
            len = v.trim().parse().unwrap_or(0);
        }
    }

    let mut body = vec![0u8; len];
    if len > 0 {
        r.read_exact(&mut body).ok()?;
    }
    Some(Http {
        method,
        path,
        body: String::from_utf8_lossy(&body).into_owned(),
    })
}

fn send(stream: &mut TcpStream, status: &str, ctype: &str, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\n\
Content-Length: {}\r\nAccess-Control-Allow-Origin: *\r\n\
Connection: close\r\n\r\n{body}",
        body.len()
    );
}

/// Escape a string for JSON.
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

/// A string field from flat JSON. Enough for the fields these
/// endpoints read; nothing here needs a general parser.
pub fn json_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let k = body.find(&pat)?;
    let rest = &body[k + pat.len()..];
    let c = rest.find(':')? + 1;
    let tail = rest[c..].trim_start();
    if !tail.starts_with('"') {
        return None;
    }
    let b = tail[1..].as_bytes();
    let mut out = String::new();
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => return Some(out),
            b'\\' => {
                i += 1;
                match *b.get(i)? {
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'r' => out.push('\r'),
                    b'u' => {
                        let hex = tail.get(i + 2..i + 6)?;
                        out.push(char::from_u32(u32::from_str_radix(hex, 16).ok()?)?);
                        i += 4;
                    }
                    c => out.push(c as char),
                }
                i += 1;
            }
            _ => {
                let n = if b[i] < 0x80 {
                    1
                } else if b[i] >> 5 == 0b110 {
                    2
                } else if b[i] >> 4 == 0b1110 {
                    3
                } else {
                    4
                };
                out.push_str(tail.get(1 + i..1 + i + n)?);
                i += n;
            }
        }
    }
    None
}

pub fn json_usize(body: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\"");
    let k = body.find(&pat)?;
    let rest = &body[k + pat.len()..];
    let c = rest.find(':')? + 1;
    let tail = rest[c..].trim_start();
    let end = tail.find(|ch: char| !ch.is_ascii_digit())?;
    tail[..end].parse().ok()
}

pub fn json_bool(body: &str, key: &str) -> bool {
    let pat = format!("\"{key}\"");
    body.find(&pat)
        .and_then(|k| {
            let rest = &body[k + pat.len()..];
            let c = rest.find(':')? + 1;
            Some(rest[c..].trim_start().starts_with("true"))
        })
        .unwrap_or(false)
}

/// Flatten `messages` into a prompt using a chat template.
///
/// Zeru does not carry a model's Jinja template, so this writes the
/// ChatML form that Qwen uses and most instruct models accept. A model
/// with a different template produces worse output, not wrong output,
/// and `/v1/completions` is there for callers who want exact control.
pub fn chat_prompt(body: &str, style: Chat) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    while let Some(k) = body[i..].find("\"role\"") {
        let start = i + k;
        let role = json_str(&body[start..], "role").unwrap_or_default();
        let content = json_str(&body[start..], "content").unwrap_or_default();
        match style {
            Chat::Gemma => {
                // Gemma has no system turn and calls the assistant
                // "model".
                let r = if role == "assistant" { "model" } else { "user" };
                out.push_str(&format!(
                    "<start_of_turn>{r}\n{content}<end_of_turn>\n"
                ));
            }
            Chat::Llama => {
                out.push_str(&format!("<|{role}|>\n{content}</s>\n"));
            }
            Chat::ChatMl => {
                out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
            }
        }
        i = start + 6;
    }
    out.push_str(match style {
        Chat::Gemma => "<start_of_turn>model\n",
        Chat::Llama => "<|assistant|>\n",
        Chat::ChatMl => "<|im_start|>assistant\n",
    });
    out
}

/// Which chat template a model was tuned on.
///
/// Zeru does not carry the Jinja template, so the format is chosen by
/// what the model's own vocabulary holds: a model with
/// `<start_of_turn>` was tuned on Gemma's format, and wrapping its
/// turns in ChatML instead produces fluent text that ignores the
/// question.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Chat {
    ChatMl,
    Gemma,
    Llama,
}

/// What the loop needs from the HTTP layer.
pub struct Serving {
    pub model: String,
    pub tx: Sender<Request>,
    /// Text in, token ids out.
    pub encode: Box<dyn Fn(&str) -> Vec<u32> + Send + Sync>,
    pub decode: Box<dyn Fn(&[u32]) -> String + Send + Sync>,
    /// Ids to raw bytes, with no UTF-8 repair. Streaming diffs these:
    /// a character can span several tokens, and repaired text is not
    /// an extension of the repaired text before it.
    pub decode_bytes: Box<dyn Fn(&[u32]) -> Vec<u8> + Send + Sync>,
    /// Ids that end a generation.
    pub stop: Vec<u32>,
    /// Which chat template to write for /v1/chat/completions.
    pub chat: Chat,
}

/// Accept connections until the process is killed.
pub fn listen(addr: &str, s: Serving) -> Result<(), String> {
    let l = TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!("listening on http://{addr}");
    eprintln!("  POST /v1/chat/completions");
    eprintln!("  POST /v1/completions");
    eprintln!("  GET  /v1/models");

    for c in l.incoming() {
        let Ok(mut stream) = c else { continue };
        let Some(req) = read_request(&mut stream) else {
            continue;
        };
        handle(&mut stream, &req, &s);
    }
    Ok(())
}

fn handle(stream: &mut TcpStream, req: &Http, s: &Serving) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => send(stream, "200 OK", "application/json", "{\"status\":\"ok\"}"),
        ("GET", "/v1/models") => {
            let b = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\
\"object\":\"model\",\"created\":{now},\"owned_by\":\"zeru\"}}]}}",
                esc(&s.model)
            );
            send(stream, "200 OK", "application/json", &b);
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let chat = req.path.ends_with("chat/completions");
            let text = if chat {
                chat_prompt(&req.body, s.chat)
            } else {
                json_str(&req.body, "prompt").unwrap_or_default()
            };
            if text.is_empty() {
                send(
                    stream,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":{\"message\":\"empty prompt\",\"type\":\"invalid_request_error\"}}",
                );
                return;
            }
            let ids = (s.encode)(&text);
            // ZERU_TRACE_HTTP prints what the engine actually receives.
            // Encoding is the one step between a request and the model
            // that cannot be read off either end.
            if std::env::var("ZERU_TRACE_HTTP").is_ok() {
                eprintln!("prompt {text:?}\n  ids {ids:?}\n  stop {:?}", s.stop);
            }
            let max_tokens = json_usize(&req.body, "max_tokens").unwrap_or(128);
            let streaming = json_bool(&req.body, "stream");

            let (tx, rx) = std::sync::mpsc::channel();
            if s.tx
                .send(Request {
                    prompt: ids,
                    max_tokens,
                    stop: s.stop.clone(),
                    reply: Some(tx),
                })
                .is_err()
            {
                send(
                    stream,
                    "503 Service Unavailable",
                    "application/json",
                    "{\"error\":{\"message\":\"engine stopped\",\"type\":\"server_error\"}}",
                );
                return;
            }

            let obj = if chat { "chat.completion.chunk" } else { "text_completion" };

            if streaming {
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n\
Connection: close\r\n\r\n"
                );
                // The first chunk of a chat stream carries the role and
                // no content, which is what the OpenAI clients expect
                // before any text arrives.
                if chat {
                    let _ = write!(
                        stream,
                        "data: {{\"id\":\"zeru-{now}\",\"object\":\"{obj}\",\
\"created\":{now},\"model\":\"{}\",\"choices\":[{{\"index\":0,\
\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
                        esc(&s.model)
                    );
                }
                // Decode incrementally, at the byte level.
                //
                // A token is not a character. Decoding the growing
                // prefix to a *string* each time and diffing looks
                // right and is not: the partial bytes of a character
                // decode to U+FFFD, which vanishes once the next token
                // completes it, so the new text is not an extension of
                // the old. Diffing bytes avoids that, and the new
                // bytes are then held back until they form whole
                // characters -- SSE carries JSON, which must be valid
                // UTF-8.
                let mut toks: Vec<u32> = Vec::new();
                let mut sent = 0usize; // bytes already written
                let mut held: Vec<u8> = Vec::new(); // an incomplete tail
                let mut flush = |stream: &mut TcpStream, piece: &str| {
                    let delta = if chat {
                        format!("\"delta\":{{\"content\":\"{}\"}}", esc(piece))
                    } else {
                        format!("\"text\":\"{}\"", esc(piece))
                    };
                    write!(
                        stream,
                        "data: {{\"id\":\"zeru-{now}\",\"object\":\"{obj}\",\
\"created\":{now},\"model\":\"{}\",\"choices\":[{{\"index\":0,{delta},\
\"finish_reason\":null}}]}}\n\n",
                        esc(&s.model)
                    )
                    .is_ok()
                };
                while let Ok(ev) = rx.recv() {
                    match ev {
                        Event::Token(t) => {
                            toks.push(t);
                            let whole = (s.decode_bytes)(&toks);
                            if whole.len() <= sent {
                                continue;
                            }
                            held.extend_from_slice(&whole[sent..]);
                            sent = whole.len();
                            // Emit the valid prefix; keep any trailing
                            // bytes of a half-finished character for
                            // the next token.
                            let good = match std::str::from_utf8(&held) {
                                Ok(_) => held.len(),
                                Err(e) => e.valid_up_to(),
                            };
                            if good == 0 {
                                continue;
                            }
                            let piece = String::from_utf8_lossy(&held[..good]).into_owned();
                            held.drain(..good);
                            if !flush(stream, &piece) {
                                // Client hung up. Stop writing; the
                                // engine finishes on its own.
                                return;
                            }
                        }
                        Event::Done => break,
                    }
                }
                let _ = write!(
                    stream,
                    "data: {{\"id\":\"zeru-{now}\",\"object\":\"{obj}\",\
\"created\":{now},\"model\":\"{}\",\"choices\":[{{\"index\":0,\
\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n",
                    esc(&s.model)
                );
            } else {
                let mut toks: Vec<u32> = Vec::new();
                while let Ok(ev) = rx.recv() {
                    match ev {
                        Event::Token(t) => toks.push(t),
                        Event::Done => break,
                    }
                }
                let out = (s.decode)(&toks);
                let choice = if chat {
                    format!(
                        "{{\"index\":0,\"message\":{{\"role\":\"assistant\",\
\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}",
                        esc(&out)
                    )
                } else {
                    format!(
                        "{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"stop\"}}",
                        esc(&out)
                    )
                };
                let obj = if chat { "chat.completion" } else { "text_completion" };
                let b = format!(
                    "{{\"id\":\"zeru-{now}\",\"object\":\"{obj}\",\"created\":{now},\
\"model\":\"{}\",\"choices\":[{choice}],\
\"usage\":{{\"prompt_tokens\":0,\"completion_tokens\":{},\
\"total_tokens\":{}}}}}",
                    esc(&s.model),
                    toks.len(),
                    toks.len()
                );
                send(stream, "200 OK", "application/json", &b);
            }
        }
        ("OPTIONS", _) => send(stream, "204 No Content", "text/plain", ""),
        _ => send(
            stream,
            "404 Not Found",
            "application/json",
            "{\"error\":{\"message\":\"no such endpoint\",\"type\":\"invalid_request_error\"}}",
        ),
    }
}
