//! Binary and ASCII STL mesh ingest with strict validation (rejecting 0 triangles or non-finite coords).

#[derive(Debug, Clone, Copy)]
pub struct StlTriangle {
    pub normal: [f32; 3],
    pub verts: [[f32; 3]; 3],
}

#[derive(Debug, Clone)]
pub struct StlMesh {
    pub triangles: Vec<StlTriangle>,
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
}

fn validate_vec3(v: [f32; 3]) -> Result<(), &'static str> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() { Ok(()) } else { Err("STL contains non-finite coordinate") }
}

pub fn parse_binary_stl(bytes: &[u8]) -> Result<StlMesh, &'static str> {
    if bytes.len() < 84 { return Err("STL buffer shorter than 84-byte header"); }
    let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    if count == 0 { return Err("STL contains zero triangles"); }
    if bytes.len() < 84 + count * 50 { return Err("STL truncated triangle payload"); }
    let mut triangles = Vec::with_capacity(count);
    let (mut bmin, mut bmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let rf32 = |o: usize| f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    for t in 0..count {
        let base = 84 + t * 50;
        let normal = [rf32(base), rf32(base + 4), rf32(base + 8)];
        validate_vec3(normal)?;
        let mut verts = [[0.0_f32; 3]; 3];
        for (vi, v) in verts.iter_mut().enumerate() {
            let vo = base + 12 + vi * 12;
            *v = [rf32(vo), rf32(vo + 4), rf32(vo + 8)];
            validate_vec3(*v)?;
            for d in 0..3 { bmin[d] = bmin[d].min(v[d]); bmax[d] = bmax[d].max(v[d]); }
        }
        triangles.push(StlTriangle { normal, verts });
    }
    Ok(StlMesh { triangles, bmin, bmax })
}

pub fn parse_ascii_stl(text: &str) -> Result<StlMesh, &'static str> {
    let mut triangles = Vec::new();
    let (mut bmin, mut bmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let mut cur_normal = [0.0_f32; 3];
    let mut cur_verts: Vec<[f32; 3]> = Vec::with_capacity(3);
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("facet normal") {
            let nums: Vec<f32> = rest.split_whitespace().filter_map(|s| s.parse::<f32>().ok()).collect();
            if nums.len() != 3 { return Err("Malformed ASCII STL facet normal"); }
            cur_normal = [nums[0], nums[1], nums[2]];
            validate_vec3(cur_normal)?;
            cur_verts.clear();
        } else if let Some(rest) = line.strip_prefix("vertex") {
            let nums: Vec<f32> = rest.split_whitespace().filter_map(|s| s.parse::<f32>().ok()).collect();
            if nums.len() != 3 { return Err("Malformed ASCII STL vertex"); }
            let v = [nums[0], nums[1], nums[2]];
            validate_vec3(v)?;
            for d in 0..3 { bmin[d] = bmin[d].min(v[d]); bmax[d] = bmax[d].max(v[d]); }
            cur_verts.push(v);
        } else if line.starts_with("endfacet") {
            if cur_verts.len() != 3 { return Err("ASCII STL facet missing 3 vertices"); }
            triangles.push(StlTriangle { normal: cur_normal, verts: [cur_verts[0], cur_verts[1], cur_verts[2]] });
            cur_verts.clear();
        }
    }
    if triangles.is_empty() { return Err("ASCII STL contains zero triangles"); }
    Ok(StlMesh { triangles, bmin, bmax })
}

/// Auto-detect Binary vs ASCII STL cleanly (handles binary files whose 80-byte header starts with `solid`).
pub fn parse_stl_auto(bytes: &[u8]) -> Result<StlMesh, &'static str> {
    if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if count > 0 && bytes.len() == 84 + count * 50 {
            return parse_binary_stl(bytes);
        }
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        if text.trim_start().starts_with("solid") && text.contains("facet normal") {
            return parse_ascii_stl(text);
        }
    }
    parse_binary_stl(bytes)
}
