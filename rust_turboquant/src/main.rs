use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

// Standard 4-bit (16-level) Lloyd-Max centroids for N(0, 1)
const CENTROIDS_16: [f32; 16] = [
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326,
];

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn gen_signs(dim_pad: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut signs = Vec::with_capacity(dim_pad);
    for _ in 0..dim_pad {
        let r = splitmix64(&mut state);
        signs.push(if (r & 1) == 0 { 1.0 } else { -1.0 });
    }
    signs
}

fn fwht_inplace(x: &mut [f32]) {
    let n = x.len();
    let mut h = 1;
    while h < n {
        let step = h * 2;
        for i in (0..n).step_by(step) {
            for j in i..(i + h) {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h = step;
    }
    let scale = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

fn rotate_vec(vec: &[f32], signs: &[f32], dim_pad: usize) -> Vec<f32> {
    let mut buf = vec![0.0f32; dim_pad];
    for (i, &v) in vec.iter().enumerate() {
        buf[i] = v * signs[i];
    }
    fwht_inplace(&mut buf);
    buf
}

#[inline]
fn quantize_4bit(val_scaled: f32) -> u8 {
    // val_scaled is already multiplied by sqrt(dim_pad) so it follows ~N(0, 1)
    let mut lo = 0usize;
    let mut hi = 15usize;
    while lo < hi {
        let mid = (lo + hi) / 2;
        let boundary = 0.5 * (CENTROIDS_16[mid] + CENTROIDS_16[mid + 1]);
        if val_scaled <= boundary {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo as u8
}

fn read_f32_bin(path: &str) -> Vec<f32> {
    let f = File::open(path).expect("failed to open f32 bin");
    let len = f.metadata().unwrap().len() as usize;
    let mut reader = BufReader::new(f);
    let mut bytes = vec![0u8; len];
    reader.read_exact(&mut bytes).expect("failed to read f32 bin");
    let mut out = Vec::with_capacity(len / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

struct TqIndex {
    n: usize,
    dim: usize,
    dim_pad: usize,
    seed: u64,
    norms: Vec<f32>,
    packed: Vec<u8>, // n * (dim_pad / 2)
}

impl TqIndex {
    fn build(vecs: &[f32], dim: usize, seed: u64) -> Self {
        let n = vecs.len() / dim;
        let dim_pad = dim.next_power_of_two();
        let signs = gen_signs(dim_pad, seed);
        let sqrt_d = (dim_pad as f32).sqrt();
        let bytes_per_vec = dim_pad / 2;

        let mut norms = Vec::with_capacity(n);
        let mut packed = vec![0u8; n * bytes_per_vec];

        for i in 0..n {
            let v = &vecs[i * dim..(i + 1) * dim];
            let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
            norms.push(norm);
            let inv_norm = if norm > 1e-9 { 1.0 / norm } else { 0.0 };
            let mut unit = vec![0.0f32; dim];
            for j in 0..dim {
                unit[j] = v[j] * inv_norm;
            }
            let rot = rotate_vec(&unit, &signs, dim_pad);
            let out_slice = &mut packed[i * bytes_per_vec..(i + 1) * bytes_per_vec];
            for b in 0..bytes_per_vec {
                let q0 = quantize_4bit(rot[2 * b] * sqrt_d);
                let q1 = quantize_4bit(rot[2 * b + 1] * sqrt_d);
                out_slice[b] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        Self { n, dim, dim_pad, seed, norms, packed }
    }

    fn save(&self, path: &str) {
        let f = File::create(path).expect("failed to create index");
        let mut w = BufWriter::new(f);
        w.write_all(&(self.n as u64).to_le_bytes()).unwrap();
        w.write_all(&(self.dim as u64).to_le_bytes()).unwrap();
        w.write_all(&(self.dim_pad as u64).to_le_bytes()).unwrap();
        w.write_all(&self.seed.to_le_bytes()).unwrap();
        for &nm in &self.norms {
            w.write_all(&nm.to_le_bytes()).unwrap();
        }
        w.write_all(&self.packed).unwrap();
    }

    fn load(path: &str) -> Self {
        let f = File::open(path).expect("failed to open index");
        let mut r = BufReader::new(f);
        let mut hdr = [0u8; 32];
        r.read_exact(&mut hdr).unwrap();
        let n = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
        let dim = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let dim_pad = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
        let seed = u64::from_le_bytes(hdr[24..32].try_into().unwrap());

        let mut norm_bytes = vec![0u8; n * 4];
        r.read_exact(&mut norm_bytes).unwrap();
        let mut norms = Vec::with_capacity(n);
        for c in norm_bytes.chunks_exact(4) {
            norms.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        let mut packed = vec![0u8; n * (dim_pad / 2)];
        r.read_exact(&mut packed).unwrap();
        Self { n, dim, dim_pad, seed, norms, packed }
    }

    fn search(&self, q: &[f32], signs: &[f32], topk: usize) -> Vec<(usize, f32)> {
        let q_rot = rotate_vec(q, signs, self.dim_pad);
        let inv_sqrt_d = 1.0 / (self.dim_pad as f32).sqrt();
        let bytes_per_vec = self.dim_pad / 2;

        // Precompute scaled centroids
        let mut c_scaled = [0.0f32; 16];
        for k in 0..16 {
            c_scaled[k] = CENTROIDS_16[k] * inv_sqrt_d;
        }

        let mut scores = Vec::with_capacity(self.n);
        for i in 0..self.n {
            let row = &self.packed[i * bytes_per_vec..(i + 1) * bytes_per_vec];
            let mut acc = 0.0f32;
            for b in 0..bytes_per_vec {
                let byte = row[b];
                let q0 = (byte & 0x0F) as usize;
                let q1 = (byte >> 4) as usize;
                acc += q_rot[2 * b] * c_scaled[q0] + q_rot[2 * b + 1] * c_scaled[q1];
            }
            scores.push((i, acc * self.norms[i]));
        }
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(topk.min(self.n));
        scores
    }
}

fn main() {
    let t_start = Instant::now();
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: rust_turboquant <build|query|bench> ...");
        std::process::exit(1);
    }

    let mut get_arg = |flag: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
    };

    match args[1].as_str() {
        "build" => {
            let vecs_path = get_arg("--vecs").expect("--vecs required");
            let dim: usize = get_arg("--dim").expect("--dim required").parse().unwrap();
            let seed: u64 = get_arg("--seed").unwrap_or_else(|| "42".to_string()).parse().unwrap();
            let out_path = get_arg("--out").expect("--out required");
            let vecs = read_f32_bin(&vecs_path);
            let idx = TqIndex::build(&vecs, dim, seed);
            idx.save(&out_path);
            let fp32_bytes = vecs.len() * 4;
            let tq_bytes = 32 + idx.norms.len() * 4 + idx.packed.len();
            println!(
                "{{\"n\":{},\"dim\":{},\"fp32_bytes\":{},\"tq_bytes\":{},\"compression_ratio\":{:.3},\"build_ms\":{:.2}}}",
                idx.n, idx.dim, fp32_bytes, tq_bytes, fp32_bytes as f64 / tq_bytes as f64,
                t_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        "query" => {
            let idx_path = get_arg("--index").expect("--index required");
            let qvec_path = get_arg("--qvec").expect("--qvec required");
            let topk: usize = get_arg("--topk").unwrap_or_else(|| "10".to_string()).parse().unwrap();
            let idx = TqIndex::load(&idx_path);
            let q = read_f32_bin(&qvec_path);
            let signs = gen_signs(idx.dim_pad, idx.seed);
            let t_search = Instant::now();
            let res = idx.search(&q[..idx.dim], &signs, topk);
            let search_us = t_search.elapsed().as_secs_f64() * 1e6;
            let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let res_str: Vec<String> = res.iter().map(|(i, s)| format!("[{},{:.6}]", i, s)).collect();
            println!(
                "{{\"cold_start_ms\":{:.3},\"search_us\":{:.2},\"results\":[{}]}}",
                total_ms, search_us, res_str.join(",")
            );
        }
        "bench" => {
            let vecs_path = get_arg("--vecs").expect("--vecs required");
            let idx_path = get_arg("--index").expect("--index required");
            let num_q: usize = get_arg("--num-queries").unwrap_or_else(|| "50".to_string()).parse().unwrap();
            let vecs = read_f32_bin(&vecs_path);
            let idx = TqIndex::load(&idx_path);
            let signs = gen_signs(idx.dim_pad, idx.seed);
            let nq = num_q.min(idx.n);

            let mut r10_sum = 0.0f64;
            let mut r20_sum = 0.0f64;
            let mut mae_sum = 0.0f64;
            let mut us_sum = 0.0f64;

            for qi in 0..nq {
                let q = &vecs[qi * idx.dim..(qi + 1) * idx.dim];
                let mut exact: Vec<(usize, f32)> = (0..idx.n)
                    .map(|i| {
                        let v = &vecs[i * idx.dim..(i + 1) * idx.dim];
                        let dot: f32 = q.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                        (i, dot)
                    })
                    .collect();
                exact.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

                let t_q = Instant::now();
                let approx = idx.search(q, &signs, 20);
                us_sum += t_q.elapsed().as_secs_f64() * 1e6;

                let exact10: Vec<usize> = exact.iter().take(10).map(|x| x.0).collect();
                let exact20: Vec<usize> = exact.iter().take(20).map(|x| x.0).collect();
                let hit10 = approx.iter().take(10).filter(|x| exact10.contains(&x.0)).count();
                let hit20 = approx.iter().take(20).filter(|x| exact20.contains(&x.0)).count();
                r10_sum += hit10 as f64 / 10.0;
                r20_sum += hit20 as f64 / 20.0;

                for (a_idx, a_score) in approx.iter().take(10) {
                    let v = &vecs[a_idx * idx.dim..(a_idx + 1) * idx.dim];
                    let exact_dot: f32 = q.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                    mae_sum += (exact_dot - a_score).abs() as f64;
                }
            }
            let fp32_bytes = vecs.len() * 4;
            let tq_bytes = 32 + idx.norms.len() * 4 + idx.packed.len();
            println!(
                "{{\"n\":{},\"dim\":{},\"num_queries\":{},\"compression_ratio\":{:.3},\"recall_at_10\":{:.4},\"recall_at_20\":{:.4},\"ip_mae_top10\":{:.5},\"avg_search_us\":{:.2}}}",
                idx.n, idx.dim, nq, fp32_bytes as f64 / tq_bytes as f64,
                r10_sum / nq as f64, r20_sum / nq as f64, mae_sum / (nq * 10) as f64, us_sum / nq as f64
            );
        }
        _ => {
            eprintln!("Unknown subcommand");
            std::process::exit(1);
        }
    }
}
