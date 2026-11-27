//! Zero-copy `mmap` readers for self-hosted WebP assets:
//!   - `TileArchive`  (`.cftil`): Hilbert-ordered WebP map tiles (`O(log N)` lookup + single-RTT batch).
//!   - `ThumbArchive` (`.cfthm`): `O(1)` Hilbert-aligned `96x96` WebP object thumbnails.
//!
//! Binary layouts: `specs/FORMATS.md` Sections 2 & 3.

use crate::geo::{hilbert_d2xy, hilbert_xy2d};
use crate::mmap::{Mmap, read_u32, read_u64};
use std::io;
use std::path::Path;

pub const CFTIL_MAGIC: &[u8; 8] = b"CFTIL001";
pub const CFTHM_MAGIC: &[u8; 8] = b"CFTHM001";

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct TileDirEntry {
    key: u64,
    off_len: u64,
}

#[inline]
pub fn tile_hilbert_key(z: u32, tx: u32, ty: u32) -> u64 {
    ((z as u64) << 48) | hilbert_xy2d(1u64 << z, tx as u64, ty as u64)
}

/// Read-only memory-mapped `.cftil` map tile archive.
pub struct TileArchive {
    mmap: Mmap,
    pub z_min: u32,
    pub z_max: u32,
    pub n_tiles: usize,
    dir_offset: usize,
}

impl TileArchive {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mmap = Mmap::open(path)?;
        let b = mmap.as_bytes();
        if b.len() < 64 || &b[0..8] != CFTIL_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad .cftil magic"));
        }
        let z_min = read_u32(b, 12);
        let z_max = read_u32(b, 16);
        let n_tiles = read_u32(b, 20) as usize;
        let dir_offset = read_u64(b, 24) as usize;
        // Validate directory bounds and alignment up front so lookups are infallible.
        let _ = unsafe { mmap.slice_at::<TileDirEntry>(dir_offset, n_tiles)? };
        // Tiles are fetched as 2x2 Hilbert blocks (~28 KB) at arbitrary zoom/pan locations;
        // MADV_RANDOM prevents 128 KB kernel readahead from evicting hot search sections.
        mmap.advise_random(0, mmap.len());
        Ok(Self { mmap, z_min, z_max, n_tiles, dir_offset })
    }

    #[inline]
    fn dir(&self) -> &[TileDirEntry] {
        unsafe { self.mmap.slice_at::<TileDirEntry>(self.dir_offset, self.n_tiles).unwrap() }
    }

    /// Look up raw WebP bytes for tile `(z, tx, ty)` with zero copies and zero allocations.
    #[inline]
    pub fn get(&self, z: u32, tx: u32, ty: u32) -> Option<&[u8]> {
        if z < self.z_min || z > self.z_max {
            return None;
        }
        let key = tile_hilbert_key(z, tx, ty);
        let dir = self.dir();
        let idx = dir.binary_search_by_key(&key, |e| e.key).ok()?;
        let ol = dir[idx].off_len;
        let off = (ol >> 20) as usize;
        let len = (ol & 0xF_FFFF) as usize;
        self.mmap.as_bytes().get(off..off + len)
    }

    /// Pack an aligned `2x2` Hilbert tile block (`bx = tx >> 1, by = ty >> 1`) — 4 consecutive
    /// Hilbert keys (~28 KB, 1 binary search + 1 contiguous SSD read).
    pub fn pack_hilbert_block2(&self, z: u32, bx: u32, by: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 * 7500);
        if z < self.z_min || z > self.z_max || z < 1 {
            return out;
        }
        let tx0 = bx << 1;
        let ty0 = by << 1;
        let k0 = tile_hilbert_key(z, tx0, ty0) & !0x3u64;
        let dir = self.dir();
        let i0 = dir.partition_point(|e| e.key < k0);
        let mut slots: [Option<&[u8]>; 4] = [None; 4];
        let raw = self.mmap.as_bytes();
        for e in &dir[i0..(i0 + 4).min(dir.len())] {
            if e.key >= k0 + 4 {
                break;
            }
            let off = (e.off_len >> 20) as usize;
            let len = (e.off_len & 0xF_FFFF) as usize;
            slots[(e.key - k0) as usize] = raw.get(off..off + len);
        }
        for dy in 0..2u32 {
            for dx in 0..2u32 {
                let tx = tx0 + dx;
                let ty = ty0 + dy;
                let idx = (tile_hilbert_key(z, tx, ty) - k0) as usize;
                out.extend_from_slice(&tx.to_le_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
                if let Some(blob) = slots[idx] {
                    out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
                    out.extend_from_slice(blob);
                } else {
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
            }
        }
        out
    }

    /// Pack EVERY tile across zoom levels `z0..=z1` (capped at `z1 <= 14`) into one sequential
    /// immutable stream `[z:u32, tx:u32, ty:u32, len:u32, webp[len]]...` (`z=11..13` across all
    /// 564 km² is only 1.72 MB -> 0 ms network latency for every low-zoom pan/zoom!).
    pub fn pack_zoom_range(&self, z0: u32, z1: u32) -> Vec<u8> {
        let z0 = z0.max(self.z_min);
        let z1 = z1.min(self.z_max).min(14);
        if z0 > z1 {
            return Vec::new();
        }
        let dir = self.dir();
        let raw = self.mmap.as_bytes();
        let k_start = (z0 as u64) << 48;
        let k_end = ((z1 as u64) + 1) << 48;
        let i0 = dir.partition_point(|e| e.key < k_start);
        let i1 = dir.partition_point(|e| e.key < k_end);
        let mut out = Vec::with_capacity((i1 - i0) * 9000);
        for e in &dir[i0..i1] {
            let z = (e.key >> 48) as u32;
            let d = e.key & ((1u64 << 48) - 1);
            let (tx, ty) = hilbert_d2xy(1u64 << z, d);
            let off = (e.off_len >> 20) as usize;
            let len = (e.off_len & 0xF_FFFF) as usize;
            if let Some(blob) = raw.get(off..off + len) {
                out.extend_from_slice(&z.to_le_bytes());
                out.extend_from_slice(&(tx as u32).to_le_bytes());
                out.extend_from_slice(&(ty as u32).to_le_bytes());
                out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
                out.extend_from_slice(blob);
            }
        }
        out
    }

    /// Pack a vertical foveated zoom shaft (`2x2` tiles directly centered under `(lon, lat)` across
    /// `z0..=z1`) in ONE single HTTP request (`z=15..19` = 20 tiles = ~160 KB total!), giving 0 ms
    /// sharp tiles at every single zoom level along a fast dive!
    pub fn pack_zoom_shaft(&self, z0: u32, z1: u32, lon: f64, lat: f64) -> Vec<u8> {
        let z0 = z0.max(self.z_min);
        let z1 = z1.min(self.z_max);
        if z0 > z1 || (z1 - z0) > 8 {
            return Vec::new();
        }
        let sin_lat = lat.to_radians().sin().clamp(-0.9999, 0.9999);
        let nx = (lon + 180.0) / 360.0;
        let ny = 0.5 - ((1.0 + sin_lat) / (1.0 - sin_lat)).ln() / (4.0 * std::f64::consts::PI);
        let mut out = Vec::with_capacity(((z1 - z0 + 1) as usize) * 4 * 8500);
        for z in z0..=z1 {
            let n = (1u64 << z) as f64;
            let tx0 = ((nx * n - 0.5).floor().max(0.0) as u32).min((1u32 << z).saturating_sub(2));
            let ty0 = ((ny * n - 0.5).floor().max(0.0) as u32).min((1u32 << z).saturating_sub(2));
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let tx = tx0 + dx;
                    let ty = ty0 + dy;
                    out.extend_from_slice(&z.to_le_bytes());
                    out.extend_from_slice(&tx.to_le_bytes());
                    out.extend_from_slice(&ty.to_le_bytes());
                    if let Some(blob) = self.get(z, tx, ty) {
                        out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
                        out.extend_from_slice(blob);
                    } else {
                        out.extend_from_slice(&0u32.to_le_bytes());
                    }
                }
            }
        }
        out
    }
}

/// Read-only memory-mapped `.cfthm` WebP object thumbnail archive (indexed by `.cfobj` object ID).
pub struct ThumbArchive {
    mmap: Mmap,
    pub n_objects: usize,
    pub thumb_px: u32,
}

impl ThumbArchive {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mmap = Mmap::open(path)?;
        let b = mmap.as_bytes();
        if b.len() < 64 || &b[0..8] != CFTHM_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad .cfthm magic"));
        }
        let n_objects = read_u32(b, 12) as usize;
        let thumb_px = read_u32(b, 16);
        let _ = unsafe { mmap.slice_at::<u64>(64, n_objects + 1)? };
        // Thumbnails are random 1 KB reads across a 3 GB archive; MADV_RANDOM kills 128 KB readahead.
        mmap.advise_random(0, mmap.len());
        Ok(Self { mmap, n_objects, thumb_px })
    }

    /// Look up raw `96x96` WebP bytes for object `id` in `O(1)` time with zero copies.
    #[inline]
    pub fn get(&self, id: usize) -> Option<&[u8]> {
        if id >= self.n_objects {
            return None;
        }
        let offs = unsafe { self.mmap.slice_at::<u64>(64, self.n_objects + 1).unwrap() };
        let o0 = offs[id] as usize;
        let o1 = offs[id + 1] as usize;
        if o1 > o0 { self.mmap.as_bytes().get(o0..o1) } else { None }
    }

    /// Pack a batch of object thumbnails into `[id: u32, len: u32, webp[len]]...` for `/thumbs_batch`.
    pub fn pack_batch(&self, ids: &[usize]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 1200);
        for &id in ids {
            out.extend_from_slice(&(id as u32).to_le_bytes());
            if let Some(blob) = self.get(id) {
                out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
                out.extend_from_slice(blob);
            } else {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hilbert_d2xy_roundtrips_all_sizes() {
        for x in 0..16u64 {
            for y in 0..16u64 {
                let d = hilbert_xy2d(16, x, y);
                assert_eq!(hilbert_d2xy(16, d), (x, y));
            }
        }
        let n = 1u64 << 19;
        for &(x, y) in &[(298600u64, 151750u64), (298601, 151751), (0, 0), (n - 1, n - 1)] {
            assert_eq!(hilbert_d2xy(n, hilbert_xy2d(n, x, y)), (x, y));
        }
    }

    #[test]
    fn hilbert_2x2_block_is_4_contiguous_keys() {
        for &(z, bx, by) in &[(12u32, 1166u32, 588u32), (18, 74650, 37726), (19, 149300, 75452)] {
            let k0 = tile_hilbert_key(z, bx << 1, by << 1) & !0x3u64;
            let mut seen = [false; 4];
            for dy in 0..2u32 {
                for dx in 0..2u32 {
                    let k = tile_hilbert_key(z, (bx << 1) + dx, (by << 1) + dy);
                    assert!(k >= k0 && k < k0 + 4, "key out of 2x2 Hilbert block");
                    seen[(k - k0) as usize] = true;
                }
            }
            assert!(seen.iter().all(|&v| v), "2x2 Hilbert block must be bijective onto [k0..k0+4)");
        }
    }
}
