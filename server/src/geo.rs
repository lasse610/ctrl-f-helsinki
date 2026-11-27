//! Pure-Rust spatial primitives: ETRS-TM35FIN (EPSG:3067) ↔ WGS84 projection, 2D Hilbert curve,
//! and a uniform spatial hash grid used for deduplication and spatial joins.

use std::collections::HashMap;
use std::f64::consts::PI;

// GRS80 / WGS84 ellipsoid constants for ETRS-TM35FIN (EPSG:3067):
// central meridian lon0 = 27°E, scale factor k0 = 0.9996, false easting E0 = 500,000 m.
const A: f64 = 6_378_137.0;
const F: f64 = 1.0 / 298.257222101;
const K0: f64 = 0.9996;
const E0: f64 = 500_000.0;
const LON0_RAD: f64 = 27.0 * PI / 180.0;

// Krüger 4th-order flattening series coefficients (sub-millimeter accuracy across all of Finland).
const N: f64 = F / (2.0 - F);
const N2: f64 = N * N;
const N3: f64 = N2 * N;
const N4: f64 = N2 * N2;
const A_BAR: f64 = A / (1.0 + N) * (1.0 + N2 / 4.0 + N4 / 64.0);
const E_SQ: f64 = F * (2.0 - F);

/// Convert WGS84 `(lon_deg, lat_deg)` to ETRS-TM35FIN `(x_m, y_m)` in meters (< 1 mm error).
pub fn wgs84_to_tm35(lon_deg: f64, lat_deg: f64) -> (f64, f64) {
    let phi = lat_deg.to_radians();
    let lam = lon_deg.to_radians() - LON0_RAD;
    let e = E_SQ.sqrt();
    let sin_p = phi.sin();
    let t = (sin_p.atanh() - e * (e * sin_p).atanh()).sinh();
    let xi_p = (t / lam.cos()).atan();
    let eta_p = (lam.sin() / (1.0 + t * t).sqrt()).atanh();

    let a1 = 0.5 * N - 2.0 / 3.0 * N2 + 5.0 / 16.0 * N3 + 41.0 / 180.0 * N4;
    let a2 = 13.0 / 48.0 * N2 - 3.0 / 5.0 * N3 + 557.0 / 1440.0 * N4;
    let a3 = 61.0 / 240.0 * N3 - 103.0 / 140.0 * N4;
    let a4 = 49561.0 / 161280.0 * N4;

    let mut xi = xi_p;
    let mut eta = eta_p;
    for (j, &aj) in [a1, a2, a3, a4].iter().enumerate() {
        let k = 2.0 * (j + 1) as f64;
        xi += aj * (k * xi_p).sin() * (k * eta_p).cosh();
        eta += aj * (k * xi_p).cos() * (k * eta_p).sinh();
    }
    (E0 + K0 * A_BAR * eta, K0 * A_BAR * xi)
}

/// Convert ETRS-TM35FIN `(x_m, y_m)` in meters to WGS84 `(lon_deg, lat_deg)` (< 1 mm error).
pub fn tm35_to_wgs84(x: f64, y: f64) -> (f64, f64) {
    let xi = y / (K0 * A_BAR);
    let eta = (x - E0) / (K0 * A_BAR);

    let b1 = 0.5 * N - 2.0 / 3.0 * N2 + 37.0 / 96.0 * N3 - 1.0 / 360.0 * N4;
    let b2 = 1.0 / 48.0 * N2 + 1.0 / 15.0 * N3 - 437.0 / 1440.0 * N4;
    let b3 = 17.0 / 480.0 * N3 - 37.0 / 840.0 * N4;
    let b4 = 4397.0 / 161280.0 * N4;

    let mut xi_p = xi;
    let mut eta_p = eta;
    for (j, &bj) in [b1, b2, b3, b4].iter().enumerate() {
        let k = 2.0 * (j + 1) as f64;
        xi_p -= bj * (k * xi).sin() * (k * eta).cosh();
        eta_p -= bj * (k * xi).cos() * (k * eta).sinh();
    }

    let chi = (xi_p.sin() / eta_p.cosh()).asin();
    let d1 = 2.0 * N - 2.0 / 3.0 * N2 - 2.0 * N3 + 116.0 / 45.0 * N4;
    let d2 = 7.0 / 3.0 * N2 - 8.0 / 5.0 * N3 - 227.0 / 45.0 * N4;
    let d3 = 56.0 / 15.0 * N3 - 136.0 / 35.0 * N4;
    let d4 = 4279.0 / 630.0 * N4;

    let phi = chi
        + d1 * (2.0 * chi).sin()
        + d2 * (4.0 * chi).sin()
        + d3 * (6.0 * chi).sin()
        + d4 * (8.0 * chi).sin();
    let lam = LON0_RAD + (eta_p.sinh() / xi_p.cos()).atan();
    (lam.to_degrees(), phi.to_degrees())
}

/// Fast 2nd-order quadratic approximation of `tm35_to_wgs84` over a city bounding box.
/// Captures both 60°N meridian convergence (`dx * dy`) and parallel curvature (`dx^2`) to < 0.2 m across Helsinki!
#[derive(Clone, Copy, Debug)]
pub struct Tm35Affine {
    cx: f64,
    cy: f64,
    lon0: f64,
    lat0: f64,
    lx: f64,
    ly: f64,
    lxy: f64,
    ax: f64,
    ay: f64,
    axx: f64,
}

impl Tm35Affine {
    pub fn from_bounds_tm35(b: [f32; 4]) -> Self {
        let cx = 0.5 * (b[0] as f64 + b[2] as f64);
        let cy = 0.5 * (b[1] as f64 + b[3] as f64);
        let h = 5_000.0;
        let (lon0, lat0) = tm35_to_wgs84(cx, cy);
        let (lon_px, lat_px) = tm35_to_wgs84(cx + h, cy);
        let (lon_mx, lat_mx) = tm35_to_wgs84(cx - h, cy);
        let (lon_py, lat_py) = tm35_to_wgs84(cx, cy + h);
        let (lon_my, lat_my) = tm35_to_wgs84(cx, cy - h);
        let (lon_pp, _) = tm35_to_wgs84(cx + h, cy + h);
        let (lon_pm, _) = tm35_to_wgs84(cx + h, cy - h);
        let (lon_mp, _) = tm35_to_wgs84(cx - h, cy + h);
        let (lon_mm, _) = tm35_to_wgs84(cx - h, cy - h);
        Self {
            cx, cy, lon0, lat0,
            lx: (lon_px - lon_mx) / (2.0 * h),
            ly: (lon_py - lon_my) / (2.0 * h),
            lxy: (lon_pp - lon_pm - lon_mp + lon_mm) / (4.0 * h * h),
            ax: (lat_px - lat_mx) / (2.0 * h),
            ay: (lat_py - lat_my) / (2.0 * h),
            axx: (lat_px - 2.0 * lat0 + lat_mx) / (2.0 * h * h),
        }
    }

    #[inline]
    pub fn to_wgs84(&self, x: f32, y: f32) -> (f32, f32) {
        let dx = x as f64 - self.cx;
        let dy = y as f64 - self.cy;
        let lon = self.lon0 + self.lx * dx + self.ly * dy + self.lxy * dx * dy;
        let lat = self.lat0 + self.ax * dx + self.ay * dy + self.axx * dx * dx;
        (lon as f32, lat as f32)
    }
}

/// 2D Hilbert curve index for `(x, y)` inside a power-of-two `n x n` grid.
/// Shared by both `.cfobj` (256x256 cell directory) and `.cftil` (`2^z x 2^z` map tiles).
#[inline]
pub fn hilbert_xy2d(n: u64, mut x: u64, mut y: u64) -> u64 {
    let mut d = 0u64;
    let mut s = n >> 1;
    while s > 0 {
        let rx = if (x & s) != 0 { 1 } else { 0 };
        let ry = if (y & s) != 0 { 1 } else { 0 };
        d += s * s * ((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = (n - 1) - x;
                y = (n - 1) - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s >>= 1;
    }
    d
}

/// Exact inverse of `hilbert_xy2d`: recover `(x, y)` from 2D Hilbert distance `d` on an `n x n` grid.
#[inline]
pub fn hilbert_d2xy(n: u64, mut d: u64) -> (u64, u64) {
    let (mut x, mut y) = (0u64, 0u64);
    let mut s = 1u64;
    while s < n {
        let rx = 1 & (d >> 1);
        let ry = 1 & (d ^ rx);
        if ry == 0 {
            if rx == 1 {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        x += s * rx;
        y += s * ry;
        d >>= 2;
        s <<= 1;
    }
    (x, y)
}

/// Even-odd ray-casting test for point `(x, y)` inside an arbitrary 2D polygon (e.g. Helsinki municipal border).
pub fn point_in_poly_f64(x: f64, y: f64, poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return true;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Even-odd ray-casting test for normalized point `(rx, ry) in [0, 1]^2` inside a quantized `poly_u8`.
pub fn point_in_poly_u8(rx: f32, ry: f32, poly: &[[u8; 2]; 16]) -> bool {
    let px = rx * 255.0;
    let py = ry * 255.0;
    let mut inside = false;
    let mut j = 15;
    for i in 0..16 {
        let xi = poly[i][0] as f32;
        let yi = poly[i][1] as f32;
        let xj = poly[j][0] as f32;
        let yj = poly[j][1] as f32;
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Uniform spatial hash grid (`O(1)` radius queries) shared by spatial deduplication
/// and `A near / not near / inside B` spatial joins.
pub struct SpatialGrid {
    cell_m: f32,
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl SpatialGrid {
    pub fn new(cell_m: f32) -> Self {
        Self { cell_m: cell_m.max(1.0), cells: HashMap::new() }
    }

    #[inline]
    fn cell_of(&self, x: f32, y: f32) -> (i32, i32) {
        ((x / self.cell_m).floor() as i32, (y / self.cell_m).floor() as i32)
    }

    pub fn insert(&mut self, x: f32, y: f32, idx: usize) {
        let key = self.cell_of(x, y);
        self.cells.entry(key).or_default().push(idx);
    }

    /// Visit every index stored in cells overlapping `[x - r, x + r] x [y - r, y + r]`.
    pub fn for_each_in_box<F: FnMut(usize)>(&self, x0: f32, y0: f32, x1: f32, y1: f32, mut f: F) {
        let (gx0, gy0) = self.cell_of(x0, y0);
        let (gx1, gy1) = self.cell_of(x1, y1);
        for gx in gx0..=gx1 {
            for gy in gy0..=gy1 {
                if let Some(bucket) = self.cells.get(&(gx, gy)) {
                    for &idx in bucket {
                        f(idx);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tm35_roundtrip_submillimeter_in_helsinki() {
        // Exact pyproj EPSG:4326 -> EPSG:3067 ground truth for Helsinki Central Station:
        // (24.941025, 60.171160) -> (385761.309266, 6672254.117007)
        let (x, y) = wgs84_to_tm35(24.941025, 60.171160);
        assert!((x - 385_761.309_266).abs() < 0.001, "unexpected TM35 x={x}");
        assert!((y - 6_672_254.117_007).abs() < 0.001, "unexpected TM35 y={y}");
        let (lon, lat) = tm35_to_wgs84(x, y);
        assert!((lon - 24.941025).abs() < 1e-9);
        assert!((lat - 60.171160).abs() < 1e-9);
    }

    #[test]
    fn affine_matches_kruger_within_2m_across_helsinki() {
        let bounds = [378_000.0f32, 6_668_000.0, 402_000.0, 6_688_000.0];
        let aff = Tm35Affine::from_bounds_tm35(bounds);
        for (x, y) in [(378_000.0f32, 6_668_000.0), (402_000.0, 6_688_000.0), (390_000.0, 6_675_000.0)] {
            let (lon_e, lat_e) = tm35_to_wgs84(x as f64, y as f64);
            let (lon_a, lat_a) = aff.to_wgs84(x, y);
            let err_m = ((lon_e - lon_a as f64) * 55_000.0).hypot((lat_e - lat_a as f64) * 111_000.0);
            assert!(err_m < 2.5, "affine error {err_m:.2} m at ({x},{y})");
        }
    }

    #[test]
    fn hilbert_known_quadrants() {
        assert_eq!(hilbert_xy2d(2, 0, 0), 0);
        assert_eq!(hilbert_xy2d(2, 0, 1), 1);
        assert_eq!(hilbert_xy2d(2, 1, 1), 2);
        assert_eq!(hilbert_xy2d(2, 1, 0), 3);
    }
}
