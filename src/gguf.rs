//! Zero-copy GGUF v3 reader + token vocabulary table for electron.

use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::path::Path;

pub const MAGIC: u32 = 0x4655_4747;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q40,
    Q50,
    Q80,
    Q4K,
    Q6K,
    /// BitNet.cpp fork ternary type (id 36). Upstream ggml leaves 36
    /// unassigned; Microsoft BitNet defines I2_S there. Measured
    /// geometry (I2_S GGUF specification): 128 weights per 32-byte
    /// block, codes 0/1/2 = -1/0/+1, one f32 tensor scale after the
    /// packed data, file gap = n/4 + 32.
    I2S,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q40,
            6 => Self::Q50,
            8 => Self::Q80,
            12 => Self::Q4K,
            14 => Self::Q6K,
            36 => Self::I2S,
            other => Self::Other(other),
        }
    }

    pub fn block_size(self) -> Option<u64> {
        match self {
            Self::F32 | Self::F16 => Some(1),
            Self::Q40 | Self::Q50 | Self::Q80 => Some(32),
            Self::Q4K | Self::Q6K => Some(256),
            Self::I2S => Some(128),
            Self::Other(_) => None,
        }
    }

    pub fn type_size(self) -> Option<u64> {
        match self {
            Self::F32 => Some(4),
            Self::F16 => Some(2),
            Self::Q40 => Some(18),
            Self::Q50 => Some(22),
            Self::Q80 => Some(34),
            Self::Q4K => Some(144),
            Self::Q6K => Some(210),
            Self::I2S => Some(32),
            Self::Other(_) => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

#[derive(Debug, Default)]
pub struct Metadata(BTreeMap<String, Value>);

impl Metadata {
    pub fn get_str(&self, k: &str) -> Option<&str> {
        match self.0.get(k) {
            Some(Value::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn get_u32(&self, k: &str) -> Option<u32> {
        match self.0.get(k) {
            Some(Value::U32(v)) => Some(*v),
            Some(Value::U64(v)) => u32::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn get_bool(&self, k: &str) -> Option<bool> {
        match self.0.get(k) {
            Some(Value::Bool(v)) => Some(*v),
            Some(Value::U32(v)) => Some(*v != 0),
            _ => None,
        }
    }
    pub fn get_f32(&self, k: &str) -> Option<f32> {
        match self.0.get(k) {
            Some(Value::F32(v)) => Some(*v),
            Some(Value::F64(v)) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn get_array_str(&self, k: &str) -> Option<Vec<String>> {
        match self.0.get(k) {
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| match v {
                    Value::Str(s) => Ok(s.clone()),
                    _ => Err(()),
                })
                .collect::<Result<_, _>>()
                .ok(),
            _ => None,
        }
    }
    pub fn get_array_f32(&self, k: &str) -> Option<Vec<f32>> {
        match self.0.get(k) {
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| match v {
                    Value::F32(x) => Ok(*x),
                    Value::F64(x) => Ok(*x as f32),
                    _ => Err(()),
                })
                .collect::<Result<_, _>>()
                .ok(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elems(&self) -> u64 {
        self.shape.iter().product()
    }
    pub fn stored_bytes(&self) -> Option<u64> {
        if self.ty == GgmlType::I2S {
            // Packed blocks + f32 scale + alignment pad to the file's
            // 32-byte tensor gap (measured on bitnet-b1.58-2b file).
            return Some(self.n_elems().div_ceil(128) * 32 + 32);
        }
        let bs = self.ty.block_size()?;
        let ts = self.ty.type_size()?;
        Some((self.n_elems() / bs) * ts)
    }
}

/// Dequantize one BitNet I2_S tensor: 128-weight
/// blocks; byte gp holds weights gp, gp+32, gp+64, gp+96 in fields
/// [7:6], [5:4], [3:2], [1:0]; codes 0/1/2 map to -1/0/+1 times the
/// tensor f32 scale at offset n/4. `src` is the stored slice from
/// `tensor_bytes` (packed + scale + pad tail; pad ignored). Returns
/// the tensor scale. Code 3 is unused by the format and maps to
/// +2*scale, mirroring the reference decoder arithmetic.
pub fn dequant_i2s(src: &[u8], dst: &mut [f32]) -> io::Result<f32> {
    if dst.len() % 128 != 0 {
        return Err(err("i2s dst len must be a multiple of 128"));
    }
    let packed = dst.len() / 4;
    if src.len() < packed + 4 {
        return Err(err("i2s src too short for packed data plus scale"));
    }
    let scale = f32::from_le_bytes([src[packed], src[packed + 1], src[packed + 2], src[packed + 3]]);
    for (blk, out) in src[..packed].chunks_exact(32).zip(dst.chunks_exact_mut(128)) {
        for gp in 0..32usize {
            let b = blk[gp];
            out[gp] = (((b >> 6) & 3) as i32 - 1) as f32 * scale;
            out[gp + 32] = (((b >> 4) & 3) as i32 - 1) as f32 * scale;
            out[gp + 64] = (((b >> 2) & 3) as i32 - 1) as f32 * scale;
            out[gp + 96] = ((b & 3) as i32 - 1) as f32 * scale;
        }
    }
    Ok(scale)
}

pub struct Gguf {
    mmap: Mmap,
    pub version: u32,
    pub metadata: Metadata,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub data_start: u64,
}

impl Gguf {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut r = Reader { buf: &mmap, pos: 0 };
        if r.u32()? != MAGIC {
            return Err(err("not a GGUF file"));
        }
        let version = r.u32()?;
        if version != 3 && version != 2 {
            return Err(err("unsupported GGUF version"));
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;
        let mut metadata = Metadata::default();
        for _ in 0..n_kv {
            let k = r.string()?;
            let v = read_value(&mut r)?;
            metadata.0.insert(k, v);
        }
        let align = metadata.get_u32("general.alignment").unwrap_or(32) as usize;
        let mut tensors = BTreeMap::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()?;
            let mut shape = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                shape.push(r.u64()?);
            }
            let ty = GgmlType::from_u32(r.u32()?);
            let offset = r.u64()?;
            tensors.insert(name.clone(), TensorInfo { name, shape, ty, offset });
        }
        let data_start = (r.pos.div_ceil(align) * align) as u64;
        Ok(Self { mmap, version, metadata, tensors, data_start })
    }

    pub fn tensor(&self, name: &str) -> io::Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| err(&format!("missing tensor {}", name)))
    }

    pub fn tensor_bytes(&self, name: &str) -> io::Result<(&TensorInfo, &[u8])> {
        let info = self.tensor(name)?;
        let bytes = info
            .stored_bytes()
            .ok_or_else(|| err(&format!("unsupported tensor type {:?}", info.ty)))?;
        let start = (self.data_start + info.offset) as usize;
        let end = start + bytes as usize;
        if end > self.mmap.len() {
            return Err(err(&format!("tensor {} out of bounds", name)));
        }
        Ok((info, &self.mmap[start..end]))
    }

    pub fn raw_slice(&self) -> &[u8] {
        &self.mmap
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
            return Err(err("truncated GGUF"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> { Ok(self.take(1)?[0]) }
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
    fn f32v(&mut self) -> io::Result<f32> { Ok(f32::from_bits(self.u32()?)) }
    fn f64v(&mut self) -> io::Result<f64> { Ok(f64::from_bits(self.u64()?)) }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
}

fn read_value(r: &mut Reader<'_>) -> io::Result<Value> {
    let ty = r.u32()?;
    read_value_of_type(r, ty)
}

fn read_value_of_type(r: &mut Reader<'_>, ty: u32) -> io::Result<Value> {
    match ty {
        0 => Ok(Value::U8(r.u8()?)),
        1 => Ok(Value::I8(r.u8()? as i8)),
        2 => Ok(Value::U16(r.u16()?)),
        3 => Ok(Value::I16(r.u16()? as i16)),
        4 => Ok(Value::U32(r.u32()?)),
        5 => Ok(Value::I32(r.u32()? as i32)),
        6 => Ok(Value::F32(r.f32v()?)),
        7 => Ok(Value::Bool(r.u8()? != 0)),
        8 => Ok(Value::Str(r.string()?)),
        9 => {
            let elem_ty = r.u32()?;
            let len = r.u64()? as usize;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_value_of_type(r, elem_ty)?);
            }
            Ok(Value::Array(items))
        }
        10 => Ok(Value::U64(r.u64()?)),
        11 => Ok(Value::I64(r.u64()? as i64)),
        12 => Ok(Value::F64(r.f64v()?)),
        _ => Err(err("unknown metadata value type")),
    }
}
