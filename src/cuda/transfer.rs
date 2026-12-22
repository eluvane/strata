//! Little-endian, fixed-width framing. No native structs or pointers on the wire.
use super::{Cuda, Error, OsHandle, Result};
use crate::{count_pages, Identity};

/// Current version of the snapshot transfer format.
pub const FORMAT_VERSION: u32 = 1;
/// Wire size of the snapshot header in bytes.
pub const HEADER_BYTES: usize = 88;
/// Header plus a zero-based 64-bit page index. Transport one handle per tag.
pub const TAG_BYTES: usize = HEADER_BYTES + 8;

/// Metadata for one fixed snapshot transfer. This is a framing check,
/// not authentication. Transfer it only over a trusted channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    /// Wire format. Unknown versions are rejected.
    pub format: u32,
    /// CUDA device UUID on the exporting side.
    pub device_uuid: [u8; 16],
    /// Local coordinates in the exporting process.
    pub source: Identity,
    /// Number of valid bytes.
    pub byte_len: usize,
    /// Physical page size in bytes.
    pub page_size: usize,
    /// Expected number of handles.
    pub page_count: usize,
    /// Unique within the exporting process, even for repeat exports.
    pub transfer: u64,
}

impl Descriptor {
    /// Encode the header without any platform-dependent padding.
    pub fn to_bytes(self) -> [u8; HEADER_BYTES] {
        let mut out = [0; HEADER_BYTES];
        out[..8].copy_from_slice(b"VRAMMVCC");
        out[8..12].copy_from_slice(&self.format.to_le_bytes());
        out[12..16].copy_from_slice(&self.source.process.to_le_bytes());
        out[16..32].copy_from_slice(&self.device_uuid);
        for (slot, value) in out[32..].as_chunks_mut::<8>().0.iter_mut().zip([
            self.source.family,
            self.source.branch,
            self.source.generation,
            self.byte_len as u64,
            self.page_size as u64,
            self.page_count as u64,
            self.transfer,
        ]) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
        out
    }

    /// Check framing, version, identities and dimensions. GPU-specific checks
    /// take place in [`Cuda::receive`] and again in [`Cuda::import`].
    ///
    /// # Errors
    /// Returns [`Error::Transfer`] for invalid framing, identity or page count,
    /// and [`Error::Layout`] for empty or oversized dimensions.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != HEADER_BYTES || &bytes[..8] != b"VRAMMVCC" {
            return Err(Error::Transfer("invalid header length or signature"));
        }
        fn read<const N: usize>(bytes: &mut &[u8]) -> Result<[u8; N]> {
            let (field, rest) = bytes
                .split_first_chunk()
                .ok_or(Error::Transfer("truncated header"))?;
            *bytes = rest;
            Ok(*field)
        }
        fn dimension(bytes: &mut &[u8]) -> Result<usize> {
            usize::try_from(u64::from_le_bytes(read(bytes)?)).map_err(|_| Error::Layout)
        }
        let mut fields = &bytes[8..];
        let format = u32::from_le_bytes(read(&mut fields)?);
        let process = u32::from_le_bytes(read(&mut fields)?);
        let meta = Self {
            format,
            device_uuid: read(&mut fields)?,
            source: Identity {
                process,
                family: u64::from_le_bytes(read(&mut fields)?),
                branch: u64::from_le_bytes(read(&mut fields)?),
                generation: u64::from_le_bytes(read(&mut fields)?),
            },
            byte_len: dimension(&mut fields)?,
            page_size: dimension(&mut fields)?,
            page_count: dimension(&mut fields)?,
            transfer: u64::from_le_bytes(read(&mut fields)?),
        };
        meta.validate()?;
        Ok(meta)
    }

    fn validate(&self) -> Result<()> {
        if self.format != FORMAT_VERSION {
            return Err(Error::Transfer("unknown format version"));
        }
        if self.transfer == 0
            || self.source.process == 0
            || self.source.family == 0
            || self.source.branch == 0
        {
            return Err(Error::Transfer("missing transfer or source identity"));
        }
        if count_pages(self.byte_len, self.page_size)? != self.page_count {
            return Err(Error::Transfer("page count does not match dimensions"));
        }
        Ok(())
    }

    fn tag(self, index: usize) -> [u8; TAG_BYTES] {
        let mut out = [0; TAG_BYTES];
        out[..HEADER_BYTES].copy_from_slice(&self.to_bytes());
        out[HEADER_BYTES..].copy_from_slice(&(index as u64).to_le_bytes());
        out
    }
}

/// A complete transfer. Handles remain owned until sent, imported or dropped.
/// Use [`Export::into_pages`] to retain their order and transfer identity.
pub struct Export {
    pub(super) meta: Descriptor,
    pub(super) handles: Vec<OsHandle>,
}

impl Export {
    /// Header for the whole transfer, including device and generation.
    pub fn descriptor(&self) -> Descriptor {
        self.meta
    }

    /// Take tagged OS handles in increasing page order. Dropping the
    /// iterator closes any remaining handles. Use SCM_RIGHTS or DuplicateHandle
    /// to transfer each handle along with its exact tag.
    pub fn into_pages(self) -> impl ExactSizeIterator<Item = ([u8; TAG_BYTES], OsHandle)> {
        let meta = self.meta;
        self.handles
            .into_iter()
            .enumerate()
            .map(move |(i, h)| (meta.tag(i), h))
    }
}

/// In-progress transfer. Dropping this value closes every accepted handle.
/// No CUDA allocation is imported until the complete transfer is validated.
#[must_use]
pub struct Receiver {
    export: Export,
    failed: bool,
}

impl Cuda {
    pub(super) fn validate(&self, meta: &Descriptor) -> Result<()> {
        meta.validate()?;
        if self.0.uuid != meta.device_uuid {
            return Err(Error::Transfer("CUDA device UUID mismatch"));
        }
        self.check(meta.page_size)
    }

    /// Check the header against this CUDA device and begin collecting pages.
    /// A failed push invalidates the receiver permanently.
    ///
    /// # Errors
    /// Rejects invalid descriptors, mismatched device UUIDs and page sizes
    /// that do not meet the device alignment requirement.
    pub fn receive(&self, meta: Descriptor) -> Result<Receiver> {
        self.validate(&meta)?;
        // Do not reserve a potentially enormous vector based on the header alone.
        Ok(Receiver {
            export: Export {
                meta,
                handles: Vec::new(),
            },
            failed: false,
        })
    }
}

impl Receiver {
    /// Add one tagged handle. On failure, close all accumulated handles.
    ///
    /// # Errors
    /// Returns [`Error::Transfer`] after a prior failure or for an unexpected tag,
    /// generation, transfer or page order. Returns [`Error::Capacity`] if the
    /// handle list cannot grow.
    pub fn push(&mut self, tag: &[u8], handle: OsHandle) -> Result<()> {
        let index = self.export.handles.len();
        if self.failed || index >= self.export.meta.page_count || tag != self.export.meta.tag(index)
        {
            self.failed = true;
            self.export.handles.clear();
            return Err(Error::Transfer("wrong page, transfer or order"));
        }
        if self.export.handles.try_reserve(1).is_err() {
            self.failed = true;
            self.export.handles.clear();
            return Err(Error::Capacity);
        }
        self.export.handles.push(handle);
        Ok(())
    }

    /// End the frame. An incomplete frame is discarded in its entirety.
    ///
    /// # Errors
    /// Returns [`Error::Transfer`] if a page is missing or any push failed.
    pub fn finish(self) -> Result<Export> {
        if self.failed || self.export.handles.len() != self.export.meta.page_count {
            return Err(Error::Transfer("incomplete or aborted transfer"));
        }
        Ok(self.export)
    }
}
