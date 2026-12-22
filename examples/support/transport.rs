//! A private connection to a copy of this executable. There is no public
//! listening socket, named pipe, globally discoverable name or handle broker.
use std::io::{self, Read, Write};
use std::process::{Child, Command, Stdio};
use vram_mvcc::cuda::{OsHandle, TAG_BYTES};

#[cfg(target_os = "linux")]
mod local {
    use super::*;
    use rustix::net::{
        recvmsg, sendmsg, RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, ReturnFlags,
        SendAncillaryBuffer, SendAncillaryMessage, SendFlags,
    };
    use std::io::{IoSlice, IoSliceMut};
    use std::mem::MaybeUninit;
    use std::os::fd::{AsFd, OwnedFd};
    use std::os::unix::net::UnixStream;

    pub(crate) type Input = UnixStream;
    pub(super) type Output = UnixStream;

    pub(super) fn spawn(cmd: &mut Command) -> io::Result<(Child, Output)> {
        let (tx, rx) = UnixStream::pair()?;
        let child = cmd.stdin(Stdio::from(OwnedFd::from(rx))).spawn()?;
        Ok((child, tx))
    }

    pub(crate) fn input() -> io::Result<Input> {
        Ok(UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?))
    }

    pub(super) fn send(
        _child: &Child,
        out: &mut Output,
        tag: [u8; TAG_BYTES],
        handle: OsHandle,
    ) -> io::Result<()> {
        // Use exactly one byte with SCM_RIGHTS. A receiver must not read
        // through a control-message boundary with buffered stream I/O.
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
        let fds = [handle.as_fd()];
        let mut control = SendAncillaryBuffer::new(&mut space);
        assert!(control.push(SendAncillaryMessage::ScmRights(&fds)));
        let sent = sendmsg(
            &*out,
            &[IoSlice::new(&tag[..1])],
            &mut control,
            SendFlags::NOSIGNAL,
        )?;
        if sent != 1 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        out.write_all(&tag[1..])
    }

    pub(crate) fn receive(input: &mut Input) -> io::Result<([u8; TAG_BYTES], OsHandle)> {
        let mut tag = [0; TAG_BYTES];
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
        let mut control = RecvAncillaryBuffer::new(&mut space);
        let received = recvmsg(
            &*input,
            &mut [IoSliceMut::new(&mut tag[..1])],
            &mut control,
            RecvFlags::CMSG_CLOEXEC,
        )?;
        if received.bytes == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        if received.flags.contains(ReturnFlags::CTRUNC) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut fd = None;
        for message in control.drain() {
            if let RecvAncillaryMessage::ScmRights(handles) = message {
                for handle in handles {
                    if fd.replace(handle).is_some() {
                        return Err(io::ErrorKind::InvalidData.into());
                    }
                }
            } else {
                return Err(io::ErrorKind::InvalidData.into());
            }
        }
        let fd = fd.ok_or(io::ErrorKind::InvalidData)?;
        input.read_exact(&mut tag[1..])?;
        Ok((tag, fd))
    }
}

#[cfg(windows)]
mod local {
    use super::*;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> RawHandle;
        fn DuplicateHandle(
            source: RawHandle,
            original: RawHandle,
            target: RawHandle,
            copy: *mut RawHandle,
            access: u32,
            inherit: i32,
            options: u32,
        ) -> i32;
    }

    pub(crate) type Input = io::Stdin;
    pub(super) type Output = std::process::ChildStdin;

    pub(super) fn spawn(cmd: &mut Command) -> io::Result<(Child, Output)> {
        let mut child = cmd.stdin(Stdio::piped()).spawn()?;
        let input = child.stdin.take().ok_or(io::ErrorKind::BrokenPipe)?;
        Ok((child, input))
    }
    pub(crate) fn input() -> io::Result<Input> {
        Ok(io::stdin())
    }

    pub(super) fn send(
        child: &Child,
        out: &mut Output,
        tag: [u8; TAG_BYTES],
        handle: OsHandle,
    ) -> io::Result<()> {
        out.write_all(&tag)?;
        let mut copy = std::ptr::null_mut();
        // SAFETY: both processes are live. Duplicate only this allocation
        // into the spawned child, non-inheritable, DUPLICATE_SAME_ACCESS.
        // On a pipe failure Peer terminates and reaps this child, reclaiming
        // any duplicate not yet received by its Rust code.
        if unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                handle.as_raw_handle(),
                child.as_raw_handle(),
                &mut copy,
                0,
                0,
                2,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        out.write_all(&(copy as u64).to_le_bytes())
    }

    pub(crate) fn receive(input: &mut Input) -> io::Result<([u8; TAG_BYTES], OsHandle)> {
        let mut tag = [0; TAG_BYTES];
        let mut raw = [0; 8];
        input.read_exact(&mut tag)?;
        input.read_exact(&mut raw)?;
        let value = u64::from_le_bytes(raw);
        if value == 0 || value == u64::MAX {
            return Err(io::ErrorKind::InvalidData.into());
        }
        // SAFETY: this internal mode accepts only the spawning trusted parent's
        // private pipe. The value is a fresh duplicate in this process, never
        // the numeric value of the parent's handle.
        Ok((tag, unsafe {
            OsHandle::from_raw_handle(value as RawHandle)
        }))
    }
}

pub(crate) use local::{input, receive, Input};

pub(crate) struct Peer {
    child: Child,
    output: Option<local::Output>,
}

impl Peer {
    pub(crate) fn start(mode: &str, generation: u64) -> io::Result<Self> {
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.arg(mode)
            .arg(generation.to_string())
            .arg(std::process::id().to_string())
            .stdout(Stdio::piped());
        let (child, output) = local::spawn(&mut cmd)?;
        Ok(Self {
            child,
            output: Some(output),
        })
    }

    pub(crate) fn write(&mut self, data: &[u8]) -> io::Result<()> {
        self.output
            .as_mut()
            .ok_or(io::ErrorKind::BrokenPipe)?
            .write_all(data)
    }

    pub(crate) fn page(&mut self, tag: [u8; TAG_BYTES], handle: OsHandle) -> io::Result<()> {
        local::send(
            &self.child,
            self.output.as_mut().ok_or(io::ErrorKind::BrokenPipe)?,
            tag,
            handle,
        )
    }

    pub(crate) fn ready(&mut self) -> io::Result<()> {
        let mut ack = [0; 1];
        self.child
            .stdout
            .as_mut()
            .ok_or(io::ErrorKind::BrokenPipe)?
            .read_exact(&mut ack)?;
        if ack != *b"R" {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(())
    }

    pub(crate) fn wait(mut self) -> io::Result<()> {
        drop(self.output.take());
        let status = self.child.wait()?;
        if !status.success() {
            return Err(io::Error::other(format!("reader exited with {status}")));
        }
        Ok(())
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        // Also reap the reader when sending a page or checking a query fails.
        drop(self.output.take());
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            drop(self.child.kill());
            drop(self.child.wait());
        }
    }
}
