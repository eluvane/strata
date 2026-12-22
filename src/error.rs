use std::fmt;

/// All fallible operations in this crate use this result type.
pub type Result<T> = std::result::Result<T, Error>;

/// A failed operation. A write failure never publishes a partially modified buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The length or page size was zero, too large, or incompatible with a descriptor.
    Layout,
    /// Host page or table storage could not be reserved.
    Capacity,
    /// Byte range outside the logical buffer.
    Bounds {
        /// Starting offset in bytes.
        offset: usize,
        /// Requested number of bytes.
        count: usize,
        /// Actual buffer length in bytes.
        len: usize,
    },
    /// The operation requires the same family, branch or a direct child.
    ForeignSnapshot,
    /// A publication superseded the expected generation.
    Conflict {
        /// Starting version.
        expected: u64,
        /// Version at publication time.
        actual: u64,
    },
    /// A previous write failed. Begin a fresh transaction.
    Aborted,
    /// The next generation would wrap around.
    VersionExhausted,
    /// An incomplete, incompatible or misordered CUDA transfer.
    Transfer(&'static str),
    /// CUDA was requested for a host buffer.
    HostBuffer,
    /// The CUDA driver, device or requested capability is missing.
    Unsupported(&'static str),
    /// A required driver symbol or an auxiliary module could not be loaded.
    Loader(String),
    /// The CUDA driver library could not be opened.
    DriverUnavailable(String),
    /// The requested page size does not meet CUDA alignment requirements.
    Alignment {
        /// Required byte multiple.
        granularity: usize,
    },
    /// A CUDA Driver API call returned a nonzero CUresult.
    Driver {
        /// Failed API function.
        call: &'static str,
        /// Numeric CUDA result code.
        code: i32,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity => write!(out, "could not reserve host storage"),
            Self::Layout => write!(out, "invalid buffer layout or page table size"),
            Self::Bounds { offset, count, len } => write!(
                out,
                "request for {count} bytes at {offset} exceeds length {len}"
            ),
            Self::Conflict { expected, actual } => write!(
                out,
                "base version {expected} is stale, current version is {actual}"
            ),
            Self::ForeignSnapshot => write!(out, "snapshot has incompatible family or branch"),
            Self::Aborted => write!(out, "transaction aborted by a failed write"),
            Self::VersionExhausted => write!(out, "version counter exhausted"),
            Self::Transfer(msg) => write!(out, "invalid snapshot transfer ({msg})"),
            Self::HostBuffer => write!(out, "this operation requires a CUDA buffer"),
            Self::Unsupported(why) => out.write_str(why),
            Self::DriverUnavailable(msg) => write!(out, "CUDA driver library unavailable ({msg})"),
            Self::Loader(msg) => write!(out, "could not load CUDA driver or entry point: {msg}"),
            Self::Alignment { granularity } => write!(
                out,
                "CUDA page size must be a positive multiple of {granularity} bytes"
            ),
            Self::Driver { call, code } => write!(out, "{call} failed with CUresult {code}"),
        }
    }
}

impl std::error::Error for Error {}
