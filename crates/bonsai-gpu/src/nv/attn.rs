//! Attention + GDN launch logic (stub).
use super::NvBackend;
use crate::{AttnArgs, Error, GdnArgs, Result};

impl NvBackend {
    pub(crate) fn attention_impl(&mut self, _a: &AttnArgs) -> Result<()> {
        Err(Error::Unavailable("attention not implemented".into()))
    }
    pub(crate) fn gdn_delta_impl(&mut self, _a: &GdnArgs) -> Result<()> {
        Err(Error::Unavailable("gdn_delta not implemented".into()))
    }
}
