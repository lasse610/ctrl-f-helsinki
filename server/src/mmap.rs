//! Read-only POSIX memory mapping with bounds- and alignment-checked typed views.
//!
//! Used by all four flat binary formats (`.cfobj`, `.cftil`, `.cfthm`, `.cftxt`) so cold
//! sections (PCA vectors, 256k vocab table, WebP tiles/thumbs) stay on NVMe until touched.

use std::fs::File;
use std::io;
use std::mem::{align_of, size_of};
use std::os::fd::AsRawFd;
use std::path::Path;
use std::slice;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn posix_madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

const POSIX_MADV_NORMAL: i32 = 0;
const POSIX_MADV_RANDOM: i32 = 1;
const POSIX_MADV_WILLNEED: i32 = 3;
#[cfg(target_os = "linux")]
const POSIX_FADV_RANDOM: i32 = 1;

/// Disable kernel readahead on a `File` descriptor used for random `pread`s (prevents 128 KB
/// readahead storms from evicting hot mmap sections out of page cache on RAM-constrained VPSs).
pub fn advise_file_random(file: &File, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    unsafe {
        posix_fadvise(file.as_raw_fd(), off as i64, len as i64, POSIX_FADV_RANDOM);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, off, len);
}

/// Read-only private memory map of an immutable file on disk.
pub struct Mmap {
    ptr: *const u8,
    len: usize,
}

// Read-only memory mappings are safe to share across threads for the lifetime of `Mmap`.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "cannot mmap empty file"));
        }
        // PROT_READ (1) and MAP_PRIVATE (2) have identical values on Linux and macOS.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Hint to the OS kernel how a byte range `[off..off+len]` will be accessed (stops wasteful readahead!).
    pub fn advise_normal(&self, off: usize, len: usize) { self.advise(off, len, POSIX_MADV_NORMAL); }
    pub fn advise_random(&self, off: usize, len: usize) { self.advise(off, len, POSIX_MADV_RANDOM); }
    pub fn advise_willneed(&self, off: usize, len: usize) { self.advise(off, len, POSIX_MADV_WILLNEED); }

    fn advise(&self, off: usize, len: usize, advice: i32) {
        if off >= self.len || len == 0 { return; }
        let clamped = len.min(self.len - off);
        unsafe { posix_madvise(self.ptr.add(off) as *mut u8, clamped, advice); }
    }

    /// Borrow a contiguous slice of `count` plain-old-data `T` values starting at `byte_offset`.
    ///
    /// # Safety
    /// `T` must have no invalid bit patterns and use `#[repr(C)]` matching the on-disk endianness.
    #[inline]
    pub unsafe fn slice_at<T: Copy>(&self, byte_offset: usize, count: usize) -> io::Result<&[T]> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .and_then(|n| byte_offset.checked_add(n))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "mmap slice overflow"))?;
        if bytes > self.len {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "mmap slice past EOF"));
        }
        let ptr = unsafe { self.ptr.add(byte_offset) };
        if !(ptr as usize).is_multiple_of(align_of::<T>()) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unaligned mmap slice"));
        }
        Ok(unsafe { slice::from_raw_parts(ptr as *const T, count) })
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { munmap(self.ptr as *mut u8, self.len) };
        }
    }
}

#[inline]
pub fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
pub fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
pub fn read_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}
