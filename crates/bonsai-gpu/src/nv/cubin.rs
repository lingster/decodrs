//! Minimal reader for the resource records of an assembled cubin (an ELF64
//! object produced by ptxas): registers per thread, shared memory and stack
//! of every kernel. Equivalent to `cuobjdump -res-usage`, without needing
//! the toolkit; `tests/resources.rs` cross-checks the two when cuobjdump is
//! installed and gates each kernel against a declared budget.
//!
//! Layout facts used (stable since CUDA 5):
//! * section `.nv.info` holds attribute records `{u8 fmt, u8 attr, u16 n}`;
//!   for `fmt == 4` (EIFMT_SVAL) `n` payload bytes follow, here
//!   `{u32 symbol index, u32 value}`.
//!   `attr 0x2f` = EIATTR_REGCOUNT, `0x23` = EIATTR_MAX_STACK_SIZE.
//! * section `.nv.shared.<kernel>` (NOBITS) has the static shared-memory
//!   size of the kernel as its size.

/// Resources one kernel needs per thread / per CTA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelRes {
    pub name: String,
    /// registers per thread (the SM register file holds 65536)
    pub regs: u32,
    /// static shared memory per CTA in bytes
    pub shared: u32,
    /// stack bytes per thread (non-zero means ptxas spilled registers)
    pub stack: u32,
}

fn u16le(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?))
}
fn u32le(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}
fn u64le(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
}
fn cstr(b: &[u8], o: usize) -> Option<String> {
    let s = b.get(o..)?;
    let end = s.iter().position(|c| *c == 0)?;
    Some(String::from_utf8_lossy(&s[..end]).into_owned())
}

struct Section {
    name: String,
    off: usize,
    size: usize,
    link: u32,
    entsize: usize,
}

/// Parse the per-kernel resource usage out of a cubin image.
pub fn resource_usage(image: &[u8]) -> Result<Vec<KernelRes>, String> {
    let bad = || "not a little-endian ELF64 cubin".to_string();
    if image.len() < 64 || &image[..4] != b"\x7fELF" || image[4] != 2 || image[5] != 1 {
        return Err(bad());
    }
    let shoff = u64le(image, 0x28).ok_or_else(bad)? as usize;
    let shentsize = u16le(image, 0x3a).ok_or_else(bad)? as usize;
    let shnum = u16le(image, 0x3c).ok_or_else(bad)? as usize;
    let shstrndx = u16le(image, 0x3e).ok_or_else(bad)? as usize;
    let raw = |i: usize| -> Option<(u32, usize, usize, u32, usize)> {
        let o = shoff + i * shentsize;
        Some((u32le(image, o)?, u64le(image, o + 0x18)? as usize, u64le(image, o + 0x20)? as usize, u32le(image, o + 0x28)?, u64le(image, o + 0x38)? as usize))
    };
    let (_, stroff, ..) = raw(shstrndx).ok_or_else(bad)?;
    let mut secs = Vec::new();
    for i in 0..shnum {
        let (name, off, size, link, entsize) = raw(i).ok_or_else(bad)?;
        secs.push(Section { name: cstr(image, stroff + name as usize).ok_or_else(bad)?, off, size, link, entsize });
    }
    let symtab = secs.iter().find(|s| s.name == ".symtab").ok_or("cubin has no .symtab")?;
    let symstr = secs.get(symtab.link as usize).ok_or_else(bad)?;
    let sym_name = |idx: u32| -> Option<String> {
        let o = symtab.off + idx as usize * symtab.entsize.max(24);
        cstr(image, symstr.off + u32le(image, o)? as usize)
    };
    let info = secs.iter().find(|s| s.name == ".nv.info").ok_or("cubin has no .nv.info")?;
    let mut out: Vec<KernelRes> = Vec::new();
    let mut records = Vec::new();
    let mut o = info.off;
    let end = info.off + info.size;
    while o + 4 <= end {
        let (fmt, attr) = (image[o], image[o + 1]);
        let n = u16le(image, o + 2).ok_or_else(bad)? as usize;
        o += 4;
        if fmt == 4 {
            if (attr == 0x2f || attr == 0x23) && n >= 8 {
                records.push((attr, u32le(image, o).ok_or_else(bad)?, u32le(image, o + 4).ok_or_else(bad)?));
            }
            o += n;
        }
    }
    for (attr, sym, val) in records {
        let name = sym_name(sym).ok_or_else(bad)?;
        let i = match out.iter().position(|k| k.name == name) {
            Some(i) => i,
            None => {
                out.push(KernelRes { name, regs: 0, shared: 0, stack: 0 });
                out.len() - 1
            }
        };
        if attr == 0x2f {
            out[i].regs = val;
        } else {
            out[i].stack = val;
        }
    }
    for s in &secs {
        if let Some(k) = s.name.strip_prefix(".nv.shared.") {
            if let Some(i) = out.iter().position(|r| r.name == k) {
                out[i].shared = s.size as u32;
            }
        }
    }
    if out.is_empty() {
        return Err("no EIATTR_REGCOUNT records found".into());
    }
    Ok(out)
}
