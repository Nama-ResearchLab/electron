//! Zero-copy `memmap2` reader for electron `.elp4` Block-32 Base-4 (`P4_2`) binary weights + ABFT tables.

use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::path::Path;

pub const ELP4_MAGIC: &[u8; 4] = b"ELP4";

#[derive(Debug, Clone)]
pub struct Elp4Header {
    pub n_layers: usize,
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub n_vocab: usize,
    pub rope_global_base: f32,
    pub rope_local_base: f32,
    pub norm_eps: f32,
}

#[derive(Debug, Clone)]
pub struct Elp4TensorMeta {
    pub name: String,
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    pub data_off: usize,
    pub data_len: usize,
    pub abft_off: usize,
    pub abft_scale_sum: i64,
}

pub struct Elp4File {
    mmap: Mmap,
    pub cfg: Elp4Header,
    pub vocab: Vec<String>,
    pub tensors: BTreeMap<String, Elp4TensorMeta>,
}

impl Elp4File {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut r = Reader { buf: &mmap, pos: 0 };
        if r.take(4)? != ELP4_MAGIC {
            return Err(err("not an ELP4 file"));
        }
        let version = r.u32()?;
        if version != 1 {
            return Err(err(&format!("unsupported ELP4 version {}", version)));
        }
        let cfg = Elp4Header {
            n_layers: r.u32()? as usize,
            n_ctx: r.u32()? as usize,
            n_embd: r.u32()? as usize,
            n_ff: r.u32()? as usize,
            n_head: r.u32()? as usize,
            n_kv_head: r.u32()? as usize,
            head_dim: r.u32()? as usize,
            sliding_window: r.u32()? as usize,
            n_vocab: r.u32()? as usize,
            rope_global_base: r.f32v()?,
            rope_local_base: r.f32v()?,
            norm_eps: r.f32v()?,
        };
        let vocab_count = r.u32()? as usize;
        let mut vocab = Vec::with_capacity(vocab_count);
        for _ in 0..vocab_count {
            let len = r.u16()? as usize;
            let bytes = r.take(len)?;
            vocab.push(String::from_utf8_lossy(bytes).into_owned());
        }
        let tensor_count = r.u32()? as usize;
        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let nlen = r.u16()? as usize;
            let name = String::from_utf8_lossy(r.take(nlen)?).into_owned();
            let dtype = r.u32()?;
            let rows = r.u32()? as usize;
            let cols = r.u32()? as usize;
            let data_off = r.u64()? as usize;
            let data_len = r.u64()? as usize;
            let abft_off = r.u64()? as usize;
            let abft_scale_sum = r.i64v()?;
            tensors.insert(
                name.clone(),
                Elp4TensorMeta {
                    name,
                    dtype,
                    rows,
                    cols,
                    data_off,
                    data_len,
                    abft_off,
                    abft_scale_sum,
                },
            );
        }
        Ok(Self { mmap, cfg, vocab, tensors })
    }

    pub fn raw(&self) -> &[u8] {
        &self.mmap
    }

    pub fn tensor_meta(&self, name: &str) -> io::Result<&Elp4TensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| err(&format!("missing ELP4 tensor {}", name)))
    }

    pub fn f32_vec(&self, name: &str) -> io::Result<Vec<f32>> {
        let m = self.tensor_meta(name)?;
        if m.dtype != 0 {
            return Err(err(&format!("{} dtype {} != 0 (F32)", name, m.dtype)));
        }
        let s = &self.mmap[m.data_off..m.data_off + m.data_len];
        Ok(s.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn abft_col_sums(&self, meta: &Elp4TensorMeta) -> Vec<i64> {
        if meta.abft_off == 0 {
            return Vec::new();
        }
        let bytes = &self.mmap[meta.abft_off..meta.abft_off + meta.cols * 8];
        bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()
    }
}

fn err(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| err("overflow"))?;
        if end > self.buf.len() {
            return Err(err("truncated ELP4"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u16(&mut self) -> io::Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> io::Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn i64v(&mut self) -> io::Result<i64> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn f32v(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
}
