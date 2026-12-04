use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_windows_rc() -> Option<PathBuf> {
    if let Ok(path) = env::var("RC") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(status) = Command::new("rc.exe").arg("/?").output() {
        if status.status.success() {
            return Some(PathBuf::from("rc.exe"));
        }
    }
    let kits_root = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(kits_root) {
        let mut versions: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        versions.sort();
        versions.reverse();
        for ver in versions {
            let candidate = ver.join("x64").join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn write_res_entry(buf: &mut Vec<u8>, res_type: u16, res_id: u16, data: &[u8]) {
    let header_size: u32 = 32;
    let data_size = data.len() as u32;
    buf.extend_from_slice(&data_size.to_le_bytes());
    buf.extend_from_slice(&header_size.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&res_type.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&res_id.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // DataVersion
    buf.extend_from_slice(&0x1030u16.to_le_bytes()); // MemoryFlags (MOVEABLE | PURE | DISCARDABLE)
    buf.extend_from_slice(&0x0409u16.to_le_bytes()); // LanguageId (en-US)
    buf.extend_from_slice(&0u32.to_le_bytes()); // Version
    buf.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
    buf.extend_from_slice(data);
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

/// Pure-Rust fallback that builds a valid Win32 `.res` file from an `.ico` without needing `rc.exe`.
fn build_icon_res_from_ico(ico_path: &Path, res_path: &Path) -> bool {
    let Ok(ico) = std::fs::read(ico_path) else {
        return false;
    };
    if ico.len() < 6 {
        return false;
    }
    let reserved = u16::from_le_bytes([ico[0], ico[1]]);
    let ico_type = u16::from_le_bytes([ico[2], ico[3]]);
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    if reserved != 0 || ico_type != 1 || count == 0 || ico.len() < 6 + count * 16 {
        return false;
    }

    let mut res = Vec::with_capacity(ico.len() + 256);
    // Standard 32-byte empty resource header
    res.extend_from_slice(&[
        0, 0, 0, 0, 0x20, 0, 0, 0, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);

    let mut group_data = Vec::with_capacity(6 + count * 14);
    group_data.extend_from_slice(&ico[0..6]);

    for i in 0..count {
        let entry = &ico[6 + i * 16..6 + (i + 1) * 16];
        let bytes_in_res = u32::from_le_bytes([entry[8], entry[9], entry[10], entry[11]]) as usize;
        let img_offset = u32::from_le_bytes([entry[12], entry[13], entry[14], entry[15]]) as usize;
        if img_offset.saturating_add(bytes_in_res) > ico.len() {
            return false;
        }
        let icon_id = (i + 1) as u16;
        // RT_ICON = 3
        write_res_entry(&mut res, 3, icon_id, &ico[img_offset..img_offset + bytes_in_res]);
        // GRPICONDIRENTRY = first 12 bytes of ICONDIRENTRY + 2-byte resource ID
        group_data.extend_from_slice(&entry[0..12]);
        group_data.extend_from_slice(&icon_id.to_le_bytes());
    }

    // RT_GROUP_ICON = 14, ID = 1
    write_res_entry(&mut res, 14, 1, &group_data);
    std::fs::write(res_path, res).is_ok()
}

fn main() {
    println!("cargo:rerun-if-changed=assets/app.rc");
    println!("cargo:rerun-if-changed=assets/app.ico");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os != "windows" || target_env != "msvc" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let rc_file = manifest_dir.join("assets").join("app.rc");
    let ico_file = manifest_dir.join("assets").join("app.ico");
    if !ico_file.is_file() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let res_file = out_dir.join("app_icon.res");

    let mut built_res = false;
    if rc_file.is_file() {
        if let Some(rc_exe) = find_windows_rc() {
            if let Ok(out) = Command::new(&rc_exe)
                .arg("/nologo")
                .arg("/fo")
                .arg(&res_file)
                .arg(&rc_file)
                .output()
            {
                built_res = out.status.success() && res_file.is_file();
            }
        }
    }

    if !built_res {
        built_res = build_icon_res_from_ico(&ico_file, &res_file);
    }

    if built_res && res_file.is_file() {
        let res_str = res_file.display().to_string();
        println!("cargo:rustc-link-arg-bin=spritefusion-pixel-snapper={res_str}");
        println!("cargo:rustc-link-arg-bin=spritefusion-pixel-snapper-studio={res_str}");
    }
}
