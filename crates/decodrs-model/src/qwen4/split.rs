//! A GGUF split into shards (`<prefix>-00001-of-0000N.gguf`): the first
//! shard holds the metadata and says how many shards there are
//! (`split.count`); the others are found by llama.cpp's naming rule
//! (`llama_split_path`: `%s-%05d-of-%05d.gguf`). Every shard is memory-mapped,
//! nothing is read whole: the 28.8 GB n-gram table of `qwen4exp` stays in the
//! page cache and is touched one row at a time.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use decodrs_gguf::{GgufFile, TensorInfo};

use crate::hparams::ModelError;

pub struct Shards {
    pub files: Vec<Arc<GgufFile>>,
    pub paths: Vec<PathBuf>,
}

/// Path of shard `no` (1-based) of `count` next to `first`, or `None` when
/// `first` does not follow the naming rule.
pub fn shard_path(first: &Path, no: usize, count: usize) -> Option<PathBuf> {
    let name = first.file_name()?.to_str()?;
    let suffix = format!("-00001-of-{count:05}.gguf");
    let prefix = name.strip_suffix(&suffix)?;
    Some(first.with_file_name(format!("{prefix}-{no:05}-of-{count:05}.gguf")))
}

impl Shards {
    /// Open `path` and, when it is shard 1 of a split, the other shards.
    pub fn open(path: &Path) -> Result<Self, ModelError> {
        let first = Arc::new(GgufFile::open(path)?);
        let count = first.meta_u64("split.count").unwrap_or(1) as usize;
        let mut files = vec![first];
        let mut paths = vec![path.to_path_buf()];
        if count > 1 {
            if files[0].meta_u64("split.no").unwrap_or(0) != 0 {
                return Err(ModelError::Unsupported(format!("{}: not the first shard", path.display())));
            }
            for no in 2..=count {
                let p = shard_path(path, no, count)
                    .ok_or_else(|| ModelError::Unsupported(format!("{}: not named like a split", path.display())))?;
                let g = GgufFile::open(&p)?;
                if g.meta_u64("split.no") != Some(no as u64 - 1) {
                    return Err(ModelError::Unsupported(format!("{}: wrong split.no", p.display())));
                }
                files.push(Arc::new(g));
                paths.push(p);
            }
            let total: usize = files.iter().map(|g| g.tensors().len()).sum();
            if let Some(want) = files[0].meta_u64("split.tensors.count") {
                if want as usize != total {
                    return Err(ModelError::Unsupported(format!("split.tensors.count {want}, found {total}")));
                }
            }
        }
        Ok(Shards { files, paths })
    }

    /// The shard with the metadata.
    pub fn meta(&self) -> &Arc<GgufFile> {
        &self.files[0]
    }

    /// The shard holding tensor `name`, and its directory entry.
    pub fn find(&self, name: &str) -> Option<(&Arc<GgufFile>, &TensorInfo)> {
        self.files.iter().find_map(|g| g.tensor(name).map(|t| (g, t)))
    }

    /// Like [`Shards::find`], as an error when absent.
    pub fn get(&self, name: &str) -> Result<(&Arc<GgufFile>, &TensorInfo), ModelError> {
        self.find(name).ok_or_else(|| ModelError::MissingTensor(name.into()))
    }
}

/// Ask the kernel to drop `path`'s pages from the page cache
/// (`posix_fadvise(POSIX_FADV_DONTNEED)`; pages mapped by a process stay).
pub fn drop_page_cache(path: &Path) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    const POSIX_FADV_DONTNEED: i32 = 4;
    let f = std::fs::File::open(path)?;
    match unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) } {
        0 => Ok(()),
        e => Err(std::io::Error::from_raw_os_error(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_names() {
        let p = Path::new("/m/Qwen-Q2_0-00001-of-00002.gguf");
        assert_eq!(shard_path(p, 2, 2).unwrap(), Path::new("/m/Qwen-Q2_0-00002-of-00002.gguf"));
        assert!(shard_path(Path::new("/m/model.gguf"), 2, 2).is_none());
        assert!(shard_path(p, 2, 3).is_none());
    }
}
