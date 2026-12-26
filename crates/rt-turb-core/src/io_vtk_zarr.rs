//! Native zero-copy I/O: Zarr v3 chunks (3D scalar & 4D velocity + metadata),
//! ParaView VTK XML (.vti) with 3-component velocity + pressure + vorticity, Binary/ASCII STL,
//! and 36-byte Arrow Flight / RTNS binary frame header with `u64` payload length.

pub use crate::stl_ingest::{parse_ascii_stl, parse_binary_stl, parse_stl_auto, StlMesh, StlTriangle};
use crate::GridShape;
use std::fs;
use std::io;
use std::path::Path;

/// Write a valid Zarr v3 3D float64 array (`zarr.json` + `c/0/0/0`).
pub fn write_zarr_v3_field(dir: &Path, grid: GridShape, field: &[f64]) -> io::Result<()> {
    if field.len() != grid.num_vertices() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Zarr 3D field length mismatch"));
    }
    let chunk_dir = dir.join("c").join("0").join("0");
    fs::create_dir_all(&chunk_dir)?;
    let meta = format!(
        "{{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[{},{},{}],\
         \"data_type\":\"float64\",\"fill_value\":0.0,\
         \"chunk_grid\":{{\"name\":\"regular\",\"configuration\":{{\"chunk_shape\":[{},{},{}]}}}},\
         \"chunk_key_encoding\":{{\"name\":\"default\",\"configuration\":{{\"separator\":\"/\"}}}},\
         \"codecs\":[{{\"name\":\"bytes\",\"configuration\":{{\"endian\":\"little\"}}}}],\
         \"attributes\":{{\"domain\":[{:.6},{:.6},{:.6}]}}}}",
        grid.nx, grid.ny, grid.nz, grid.nx, grid.ny, grid.nz, grid.lx, grid.ly, grid.lz
    );
    fs::write(dir.join("zarr.json"), meta)?;
    let mut bytes = Vec::with_capacity(field.len() * 8);
    for &v in field { bytes.extend_from_slice(&v.to_le_bytes()); }
    fs::write(chunk_dir.join("0"), bytes)
}

/// Write a valid Zarr v3 4D `(3, nx, ny, nz)` physical velocity array (`zarr.json` + `c/0/0/0/0`).
pub fn write_zarr_v3_velocity_4d(dir: &Path, grid: GridShape, u_phys: &[f64]) -> io::Result<()> {
    if u_phys.len() != grid.num_edges() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Zarr 4D velocity length mismatch"));
    }
    let chunk_dir = dir.join("c").join("0").join("0").join("0");
    fs::create_dir_all(&chunk_dir)?;
    let meta = format!(
        "{{\"zarr_format\":3,\"node_type\":\"array\",\"shape\":[3,{},{},{}],\
         \"data_type\":\"float64\",\"fill_value\":0.0,\
         \"chunk_grid\":{{\"name\":\"regular\",\"configuration\":{{\"chunk_shape\":[3,{},{},{}]}}}},\
         \"chunk_key_encoding\":{{\"name\":\"default\",\"configuration\":{{\"separator\":\"/\"}}}},\
         \"codecs\":[{{\"name\":\"bytes\",\"configuration\":{{\"endian\":\"little\"}}}}],\
         \"attributes\":{{\"domain\":[{:.6},{:.6},{:.6}],\"spacing\":[{:.6},{:.6},{:.6}]}}}}",
        grid.nx, grid.ny, grid.nz, grid.nx, grid.ny, grid.nz,
        grid.lx, grid.ly, grid.lz, grid.hx(), grid.hy(), grid.hz()
    );
    fs::write(dir.join("zarr.json"), meta)?;
    let mut bytes = Vec::with_capacity(u_phys.len() * 8);
    for &v in u_phys { bytes.extend_from_slice(&v.to_le_bytes()); }
    fs::write(chunk_dir.join("0"), bytes)
}

/// Read back a Zarr v3 3D float64 chunk written by `write_zarr_v3_field`.
pub fn read_zarr_v3_field(dir: &Path, grid: GridShape) -> io::Result<Vec<f64>> {
    let bytes = fs::read(dir.join("c").join("0").join("0").join("0"))?;
    if bytes.len() != grid.num_vertices() * 8 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Zarr chunk size mismatch"));
    }
    Ok(bytes.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)).collect())
}

/// Write ParaView VTK XML ImageData (`.vti`) for a single scalar field in strict x-fastest order.
pub fn write_vtk_vti(path: &Path, grid: GridShape, name: &str, field: &[f64]) -> io::Result<()> {
    if field.len() != grid.num_vertices() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "VTI scalar field length mismatch"));
    }
    let mut out = String::with_capacity(field.len() * 14 + 512);
    out.push_str("<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\">\n");
    out.push_str(&format!(
        "<ImageData WholeExtent=\"0 {} 0 {} 0 {}\" Origin=\"0 0 0\" Spacing=\"{:.6} {:.6} {:.6}\">\n",
        grid.nx - 1, grid.ny - 1, grid.nz - 1, grid.hx(), grid.hy(), grid.hz()
    ));
    out.push_str(&format!(
        "<Piece Extent=\"0 {} 0 {} 0 {}\"><PointData Scalars=\"{name}\">\n\
         <DataArray type=\"Float64\" Name=\"{name}\" format=\"ascii\">",
        grid.nx - 1, grid.ny - 1, grid.nz - 1
    ));
    for k in 0..grid.nz { for j in 0..grid.ny { for i in 0..grid.nx {
        out.push_str(&format!("{:.8e} ", field[(i * grid.ny + j) * grid.nz + k]));
    } } }
    out.push_str("</DataArray>\n</PointData></Piece></ImageData></VTKFile>\n");
    fs::write(path, out)
}

/// Write full CFD ParaView VTK XML ImageData (`.vti`): 3-component `velocity` + `speed` + `pressure` + `vorticity_mag`.
pub fn write_vtk_vti_full(
    path: &Path, grid: GridShape, u_phys: &[f64], pressure: &[f64], vort_mag: &[f64],
) -> io::Result<()> {
    let nv = grid.num_vertices();
    if u_phys.len() != 3 * nv || pressure.len() != nv || vort_mag.len() != nv {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "VTI full field length mismatch"));
    }
    let mut out = String::with_capacity(nv * 72 + 1024);
    out.push_str("<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\">\n");
    out.push_str(&format!(
        "<ImageData WholeExtent=\"0 {} 0 {} 0 {}\" Origin=\"0 0 0\" Spacing=\"{:.6} {:.6} {:.6}\">\n",
        grid.nx - 1, grid.ny - 1, grid.nz - 1, grid.hx(), grid.hy(), grid.hz()
    ));
    out.push_str(&format!(
        "<Piece Extent=\"0 {} 0 {} 0 {}\"><PointData Vectors=\"velocity\" Scalars=\"pressure\">\n\
         <DataArray type=\"Float64\" Name=\"velocity\" NumberOfComponents=\"3\" format=\"ascii\">",
        grid.nx - 1, grid.ny - 1, grid.nz - 1
    ));
    for k in 0..grid.nz { for j in 0..grid.ny { for i in 0..grid.nx {
        let v = (i * grid.ny + j) * grid.nz + k;
        out.push_str(&format!("{:.8e} {:.8e} {:.8e} ", u_phys[v], u_phys[nv + v], u_phys[2 * nv + v]));
    } } }
    out.push_str("</DataArray>\n<DataArray type=\"Float64\" Name=\"speed\" format=\"ascii\">");
    for k in 0..grid.nz { for j in 0..grid.ny { for i in 0..grid.nx {
        let v = (i * grid.ny + j) * grid.nz + k;
        let sp = (u_phys[v].powi(2) + u_phys[nv + v].powi(2) + u_phys[2 * nv + v].powi(2)).sqrt();
        out.push_str(&format!("{:.8e} ", sp));
    } } }
    out.push_str("</DataArray>\n<DataArray type=\"Float64\" Name=\"pressure\" format=\"ascii\">");
    for k in 0..grid.nz { for j in 0..grid.ny { for i in 0..grid.nx {
        out.push_str(&format!("{:.8e} ", pressure[(i * grid.ny + j) * grid.nz + k]));
    } } }
    out.push_str("</DataArray>\n<DataArray type=\"Float64\" Name=\"vorticity_mag\" format=\"ascii\">");
    for k in 0..grid.nz { for j in 0..grid.ny { for i in 0..grid.nx {
        out.push_str(&format!("{:.8e} ", vort_mag[(i * grid.ny + j) * grid.nz + k]));
    } } }
    out.push_str("</DataArray>\n</PointData></Piece></ImageData></VTKFile>\n");
    fs::write(path, out)
}

/// Encode 36-byte RTNS/Arrow Flight binary frame header with `u64` payload size (supports > 4 GiB grids!).
pub fn encode_arrow_flight_frame_header(step: u64, grid: GridShape, n_channels: u32) -> [u8; 36] {
    let mut hdr = [0u8; 36];
    hdr[0..4].copy_from_slice(b"RTNS");
    hdr[4..8].copy_from_slice(&n_channels.to_le_bytes());
    hdr[8..16].copy_from_slice(&step.to_le_bytes());
    hdr[16..20].copy_from_slice(&(grid.nx as u32).to_le_bytes());
    hdr[20..24].copy_from_slice(&(grid.ny as u32).to_le_bytes());
    hdr[24..28].copy_from_slice(&(grid.nz as u32).to_le_bytes());
    let payload_bytes = (grid.num_vertices() as u64) * (n_channels as u64) * 8u64;
    hdr[28..36].copy_from_slice(&payload_bytes.to_le_bytes());
    hdr
}
