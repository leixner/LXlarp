//! `opus-corpus <out>`: packets of a few kinds of Opus stream and what the
//! `opus-pure` crate (the decoder the Rust runtime and, before libopus, the
//! C++ `xapu.dll` used) decodes them to, for `tests/unit/formats/opus_test.cpp`
//! to compare libopus with.
//!
//! Per stream: `channels, packets` (u32); per packet: `len` (u32), its bytes,
//! `frames` (u32), then `frames * channels` floats (f32), all little-endian.
//! A packet of length 0 is a lost one: the decoder conceals 20 ms (960 frames).
//!
//! Each stream is a tone pair with a slow sweep and a little noise, encoded by
//! `opus-pure` with one application, bitrate and frame size: CELT, SILK and
//! hybrid packets, 2.5 to 60 ms, mono and stereo.

use opus_pure::{Application, MAX_PACKET_BYTES, OpusDecoder, OpusEncoder};

const PACKETS: usize = 6;
const LOST_FRAMES: usize = 960;

struct Stream {
    channels: usize,
    application: Application,
    bitrate: i32,
    frame: usize,
}

fn signal(channels: usize, start: usize, frames: usize, seed: &mut u32) -> Vec<f32> {
    let mut pcm = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let t = (start + i) as f32 / 48_000.0;
        for c in 0..channels {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = ((*seed >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 0.02;
            let base = 220.0 + 110.0 * c as f32 + 400.0 * t;
            let tone = 0.35 * (t * 2.0 * std::f32::consts::PI * base).sin()
                + 0.15 * (t * 2.0 * std::f32::consts::PI * base * 3.01).sin();
            pcm.push(tone + noise);
        }
    }
    pcm
}

fn main() {
    let out = std::env::args().nth(1).expect("usage: opus-corpus <out>");
    let streams = [
        Stream { channels: 1, application: Application::Audio, bitrate: 64_000, frame: 960 },
        Stream { channels: 2, application: Application::Audio, bitrate: 128_000, frame: 480 },
        Stream { channels: 1, application: Application::Voip, bitrate: 12_000, frame: 960 },
        Stream { channels: 2, application: Application::Voip, bitrate: 24_000, frame: 960 },
        Stream { channels: 2, application: Application::Audio, bitrate: 32_000, frame: 2880 },
        Stream { channels: 1, application: Application::Audio, bitrate: 48_000, frame: 120 },
    ];
    let mut corpus = Vec::new();
    let mut seed = 0x1234_5678u32;
    for s in &streams {
        let mut encoder = OpusEncoder::new(48_000, s.channels, s.application).expect("encoder");
        encoder.bitrate_bps = s.bitrate;
        let mut decoder = OpusDecoder::new(48_000, s.channels).expect("decoder");
        // The packets, a lost one after the fourth, then the rest.
        let mut packets: Vec<Vec<u8>> = (0..PACKETS)
            .map(|p| {
                let pcm = signal(s.channels, p * s.frame, s.frame, &mut seed);
                let mut packet = vec![0u8; MAX_PACKET_BYTES];
                let n = encoder.encode(&pcm, s.frame, &mut packet).expect("encode");
                packet.truncate(n);
                packet
            })
            .collect();
        packets.insert(4, Vec::new());
        corpus.extend((s.channels as u32).to_le_bytes());
        corpus.extend((packets.len() as u32).to_le_bytes());
        for packet in &packets {
            let frame_size = if packet.is_empty() { LOST_FRAMES } else { 5760 };
            let mut pcm = vec![0f32; frame_size * s.channels];
            let frames = decoder.decode(packet, frame_size, &mut pcm).expect("decode");
            corpus.extend((packet.len() as u32).to_le_bytes());
            corpus.extend(packet);
            corpus.extend((frames as u32).to_le_bytes());
            for v in &pcm[..frames * s.channels] {
                corpus.extend(v.to_le_bytes());
            }
        }
    }
    std::fs::write(&out, &corpus).expect("writing the corpus");
    println!("{} bytes, {} streams", corpus.len(), streams.len());
}
