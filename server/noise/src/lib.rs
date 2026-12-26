//! NK and its transport counters are owned by snow. Never resume a failed state.
//! The 22-byte application fragment header is inside each encrypted message.
use snow::{Builder, HandshakeState, TransportState};

const SUITE: &str = "Noise_NK_25519_ChaChaPoly_SHA256";
const FRAME: usize = 32 * 1024 - 16; // reserve the outer channel id
const LIMIT: usize = 1024 * 1024;
const TAG: usize = 16;
const HEADER: usize = 16 + 4 + 2;
const CHUNK: usize = FRAME - TAG - HEADER;
const HANDSHAKE: usize = 48; // NK with empty payloads only

type Checked<T> = Result<T, ()>;

#[derive(Default)]
struct Link {
    handshaking: Option<HandshakeState>,
    transport: Option<TransportState>,
    partial: Option<Partial>,
}

struct Partial {
    id: [u8; 16],
    size: usize,
    data: Vec<u8>,
}

impl Link {
    fn new(key: &[u8], context: &[u8], initiator: bool) -> Checked<Self> {
        if key.len() != 32 || context.is_empty() || context.len() > 512 {
            return Err(());
        }
        let builder = Builder::new(SUITE.parse().map_err(|_| ())?)
            .prologue(context)
            .map_err(|_| ())?;
        let state = if initiator {
            builder
                .remote_public_key(key)
                .and_then(Builder::build_initiator)
        } else {
            builder
                .local_private_key(key)
                .and_then(Builder::build_responder)
        };
        Ok(Self {
            handshaking: Some(state.map_err(|_| ())?),
            ..Self::default()
        })
    }

    fn handshake(&mut self, input: &[u8]) -> Checked<Vec<u8>> {
        let mut h = self.handshaking.take().ok_or(())?;
        let mut out = vec![0; HANDSHAKE];
        if !h.is_my_turn()
            && (input.len() != HANDSHAKE || h.read_message(input, &mut out).map_err(|_| ())? != 0)
        {
            return Err(());
        }
        if !h.is_handshake_finished() {
            if h.is_initiator() && !input.is_empty() {
                return Err(());
            }
            if h.write_message(&[], &mut out).map_err(|_| ())? != HANDSHAKE {
                return Err(());
            }
        } else {
            out.clear();
        }
        if h.is_handshake_finished() {
            self.transport = Some(h.into_transport_mode().map_err(|_| ())?);
        } else {
            self.handshaking = Some(h);
        }
        Ok(out)
    }

    // All but the last emitted frame have exactly FRAME bytes.
    fn seal(&mut self, body: &[u8]) -> Checked<Vec<u8>> {
        let mut t = self.transport.take().ok_or(())?;
        if !(1..=LIMIT).contains(&body.len()) {
            return Err(());
        }
        let mut clear = vec![0; FRAME - TAG];
        getrandom::fill(&mut clear[..16]).map_err(|_| ())?;
        clear[16..20].copy_from_slice(&(body.len() as u32).to_be_bytes());
        let mut out = vec![0; body.len() + body.len().div_ceil(CHUNK) * (TAG + HEADER)];
        for (i, part) in body.chunks(CHUNK).enumerate() {
            clear[20..HEADER].copy_from_slice(&(i as u16).to_be_bytes());
            clear[HEADER..HEADER + part.len()].copy_from_slice(part);
            let n = t
                .write_message(&clear[..HEADER + part.len()], &mut out[i * FRAME..])
                .map_err(|_| ())?;
            if n != part.len() + TAG + HEADER {
                return Err(());
            }
        }
        self.transport = Some(t);
        Ok(out)
    }

    // Empty output denotes a validated partial message, never an empty RPC.
    fn open(&mut self, frame: &[u8]) -> Checked<Vec<u8>> {
        let mut t = self.transport.take().ok_or(())?;
        if !(TAG + HEADER + 1..=FRAME).contains(&frame.len()) {
            return Err(());
        }
        let mut clear = vec![0; frame.len()];
        let n = t.read_message(frame, &mut clear).map_err(|_| ())?;
        let id: [u8; 16] = clear[..16].try_into().map_err(|_| ())?;
        let size = u32::from_be_bytes(clear[16..20].try_into().map_err(|_| ())?) as usize;
        let index = u16::from_be_bytes(clear[20..HEADER].try_into().map_err(|_| ())?) as usize;
        if !(1..=LIMIT).contains(&size) || n != frame.len() - TAG {
            return Err(());
        }
        let mut msg = self.partial.take().unwrap_or_else(|| Partial {
            id,
            size,
            data: Vec::new(),
        });
        if msg.id != id
            || msg.size != size
            || index * CHUNK != msg.data.len()
            || n - HEADER != CHUNK.min(size - msg.data.len())
        {
            return Err(());
        }
        msg.data.extend_from_slice(&clear[HEADER..n]);
        self.transport = Some(t);
        if msg.data.len() == size {
            Ok(msg.data)
        } else {
            self.partial = Some(msg);
            Ok(Vec::new())
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod browser {
    use super::Link;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct Initiator(Link);

    #[wasm_bindgen]
    impl Initiator {
        #[wasm_bindgen(constructor)]
        pub fn new(pin: &[u8], context: &[u8]) -> Result<Initiator, JsError> {
            Link::new(pin, context, true).map(Initiator).map_err(failed)
        }
        pub fn handshake(&mut self, input: &[u8]) -> Result<Vec<u8>, JsError> {
            self.0.handshake(input).map_err(failed)
        }
        pub fn seal(&mut self, body: &[u8]) -> Result<Vec<u8>, JsError> {
            self.0.seal(body).map_err(failed)
        }
        pub fn open(&mut self, frame: &[u8]) -> Result<Vec<u8>, JsError> {
            self.0.open(frame).map_err(failed)
        }
    }

    fn failed(_: ()) -> JsError {
        JsError::new("noise_failed")
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod pc {
    use super::Link;
    use pyo3::{exceptions::PyValueError, prelude::*};

    #[pyclass]
    struct Responder(Link);

    #[pymethods]
    impl Responder {
        #[new]
        fn new(secret: &[u8], context: &[u8]) -> PyResult<Self> {
            Link::new(secret, context, false)
                .map(Responder)
                .map_err(failed)
        }
        fn handshake(&mut self, input: &[u8]) -> PyResult<Vec<u8>> {
            self.0.handshake(input).map_err(failed)
        }
        fn seal(&mut self, body: &[u8]) -> PyResult<Vec<u8>> {
            self.0.seal(body).map_err(failed)
        }
        fn open(&mut self, frame: &[u8]) -> PyResult<Vec<u8>> {
            self.0.open(frame).map_err(failed)
        }
    }

    fn failed(_: ()) -> PyErr {
        PyValueError::new_err("noise_failed")
    }

    #[pymodule]
    fn _noise(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<Responder>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> snow::Keypair {
        Builder::new(SUITE.parse().unwrap())
            .generate_keypair()
            .unwrap()
    }

    fn connected() -> (Link, Link) {
        let keys = key();
        let mut app = Link::new(&keys.public, b"context", true).unwrap();
        let mut pc = Link::new(&keys.private, b"context", false).unwrap();
        let start = app.handshake(&[]).unwrap();
        let response = pc.handshake(&start).unwrap();
        assert!(app.handshake(&response).unwrap().is_empty());
        (app, pc)
    }

    #[test]
    fn both_directions_and_bounds() {
        let (mut app, mut pc) = connected();
        for n in [1, CHUNK, CHUNK + 1, 2 * CHUNK, LIMIT] {
            let data = vec![7; n];
            for frame in app.seal(&data).unwrap().chunks(FRAME) {
                let result = pc.open(frame).unwrap();
                if !result.is_empty() {
                    assert_eq!(result, data);
                }
            }
            assert!(pc.partial.is_none());
            assert_eq!(app.open(&pc.seal(b"ok").unwrap()).unwrap(), b"ok");
        }
        assert!(app.seal(&vec![0; LIMIT + 1]).is_err());
        assert!(pc.open(&vec![0; FRAME + 1]).is_err());
    }

    #[test]
    fn wrong_pin_or_context_rejects_first_message() {
        let keys = key();
        let start = Link::new(&keys.public, b"a", true)
            .unwrap()
            .handshake(&[])
            .unwrap();
        assert!(
            Link::new(&key().private, b"a", false)
                .unwrap()
                .handshake(&start)
                .is_err()
        );
        assert!(
            Link::new(&keys.private, b"b", false)
                .unwrap()
                .handshake(&start)
                .is_err()
        );
    }

    #[test]
    fn lost_reordered_modified_and_replayed_frames_close_the_channel() {
        for case in 0..4 {
            let (mut app, mut pc) = connected();
            let sealed = app.seal(&vec![7; 3 * CHUNK]).unwrap();
            let frames: Vec<_> = sealed.chunks(FRAME).collect();
            assert!(pc.open(frames[0]).unwrap().is_empty());
            let mut invalid = match case {
                0 => app.seal(b"next").unwrap(),
                1 => frames[2].to_vec(),
                2 => frames[1].to_vec(),
                _ => frames[0].to_vec(),
            };
            if case == 2 {
                invalid[24] ^= 1;
            }
            assert!(pc.open(&invalid).is_err());
            assert!(pc.open(frames[1]).is_err());
            assert!(pc.seal(b"next").is_err());
        }
    }
}
